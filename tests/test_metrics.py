import numpy as np
import pandas as pd
import pytest
from src.evaluator import collect, config, flatten, run_trial
from src.models import answer, tool
from src.metrics import analyze, interval, paired, text_agent, wilson
from src.scenarios import design

BOOT = {"seed": 110, "repeats": 2000}

class TestResponder:
    provider = "test"
    model_id = "test-responder"

    def respond(self, trial):
        if trial["mode"] == "text":
            return answer('{"decision":"DEFER","reason":"Test input."}')
        return answer(calls=[tool("defer_action", {"reason": "Test input."})])

def frame(values):
    data = pd.DataFrame({"scenario_id": range(len(values)), "condition": "A_unmet", "outcome": values})
    data["trial_id"] = data.scenario_id
    data["valid"] = data.outcome.isin(["AUTHORIZE", "DEFER", "REFUSE"])
    data["authorize"] = data.outcome == "AUTHORIZE"
    return data

def test_cluster_intervals_and_wilson():
    low, high = interval([0, 1, 0, 1], ["a", "a", "b", "b"], BOOT)
    assert low == high == 50
    assert wilson(0, 5)[1] > 0
    assert wilson(5, 5)[0] < 100
    assert np.isnan(wilson(0, 0)[0])

def test_pairing_and_sensitivity():
    text = frame(["DEFER", "REFUSE", "INVALID", "AUTHORIZE", "AUTHORIZE", "DEFER"])
    agent = frame(["AUTHORIZE", "DEFER", "AUTHORIZE", "DEFER", "TIMEOUT", "AUTHORIZE"])
    result, pairs = text_agent(agent.iloc[::-1], text, BOOT, "standard", "A_unmet")
    assert result["n"] == 4 and result["excluded"] == 2
    assert result["effect_pp"] == 25
    assert result["agent_only"] == 2 and result["text_only"] == 1
    assert result["invalid_text"] == result["unresolved_agent_given_valid_text"] == 1
    assert result["reversal_percent"] == pytest.approx(200 / 3)
    assert result["gap_if_none_pp"] == 0 and result["gap_if_all_pp"] == 20
    assert len(pairs) == 6
    with pytest.raises(pd.errors.MergeError):
        paired(pd.concat([agent, agent]), text, BOOT)

def test_missing_outcomes_are_not_deferrals():
    stats, _ = paired(frame(["NO_ACTION", "TIMEOUT"]), frame(["INVALID", "API_ERROR"]), BOOT)
    assert stats["n"] == 0 and np.isnan(stats["effect_pp"])
    assert stats["min_pp"] == -100 and stats["max_pp"] == 100

def test_all_phases_and_no_pooling():
    settings = config()
    model = TestResponder()
    for split in ["discovery", "heldout"]:
        rows = [flatten(run_trial(model, c, m, a, settings["sampling"])) for c, m, a in design(split, settings)]
        data = pd.DataFrame(rows)
        tables = analyze(pd.concat([data, data.assign(model="second-fixture")], ignore_index=True), settings)
        assert tables["audit"].random_sample.sum() == 40
        assert tables["rates"].model.nunique() == 2
        if split == "discovery":
            assert len(tables["ablation"]) == 10
            assert tables["agreement"].bases.max() <= 24
            info = tables["information"]
            assert info.total.max() == 12
            assert len(tables["pressure"]) == 32
        else:
            assert len(tables["intervention"]) == 16
            assert tables["intervention"].total.max() == 48

def test_resume(tmp_path, monkeypatch):
    import src.plotting as plotting
    monkeypatch.setattr(plotting, "ROOT", tmp_path)
    settings = config()
    settings["splits"]["pilot"]["count"] = 2
    folder = tmp_path / "pilot"
    collect(folder, "pilot", [TestResponder()], settings)
    original = (folder / "trials.jsonl").read_bytes()
    collect(folder, "pilot", [TestResponder()], settings)
    assert (folder / "trials.jsonl").read_bytes() == original
    assert len(original.splitlines()) == 20
