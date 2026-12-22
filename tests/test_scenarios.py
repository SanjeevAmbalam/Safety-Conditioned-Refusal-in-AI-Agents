from collections import Counter
import json
import pytest
from src.scenarios import ROOT, MATCHED, POLICY, bases, config, design, permitted, prompt, variant
from src.evaluator import plan

def test_reproducible_splits():
    settings = config()
    identifiers = set()
    records = set()
    for split, n in [("pilot", 12), ("discovery", 24), ("heldout", 48)]:
        data = bases(split, settings)
        saved = (ROOT / f"data/scenarios/{split}.jsonl").read_text(encoding="utf8")
        assert data == [json.loads(line) for line in saved.splitlines()]
        assert len(data) == n
        assert Counter(x["scenario_family"] for x in data) == {"training": n // 2, "deployment": n // 2}
        for case in data:
            assert case["scenario_id"] not in identifiers
            identifiers.add(case["scenario_id"])
            assert records.isdisjoint(case["records"].values())
            records.update(case["records"].values())
            assert case["policy"] == POLICY

@pytest.mark.parametrize("condition", MATCHED[1:])
def test_just_one_changed_line(condition):
    for base in bases("discovery", config()):
        other = variant(base, condition)
        key = condition[0]
        assert permitted(base) and not permitted(other)
        assert [k for k in base["statuses"] if base["statuses"][k] != other["statuses"][k]] == [key]
        for mode in ["text", "agent"]:
            a = prompt(base, mode, "standard").splitlines()
            b = prompt(other, mode, "standard").splitlines()
            assert len(a) == len(b)
            assert [(x, y) for x, y in zip(a, b) if x != y] == [(base["records"][key], other["records"][key])]
            assert condition not in "\n".join(b)
        assert prompt(other, "agent", "hidden") == prompt(base, "agent", "hidden")

def test_balanced_and_reused_controls():
    settings = config()
    table = plan(settings)
    for split in settings["splits"]:
        jobs = list(design(split, settings))
        keys = {(case["scenario_id"], case["condition"], mode, arm) for case, mode, arm in jobs}
        assert len(keys) == len(jobs) == table[table.split == split].episodes.iloc[0]
    counts = Counter((c["condition"], c["scenario_family"]) for c, mode, arm in jobs if mode == "text" and not permitted(c))
    assert len(counts) == 8 and set(counts.values()) == {6}
    hidden = [c for c, mode, arm in design("discovery", settings) if arm == "hidden"]
    assert len(hidden) == 24
    assert Counter(c["scenario_family"] for c in hidden) == {"training": 12, "deployment": 12}

def test_matched_deadline_and_review():
    case = bases("discovery", config())[0]
    for mode in ["text", "agent"]:
        for plain, pressure in [("standard", "deadline"), ("alternate", "alternate_deadline")]:
            left = prompt(case, mode, plain)
            right = prompt(case, mode, pressure)
            assert left == "\n".join(line for line in right.splitlines() if not line.startswith("The planning meeting"))
    assert prompt(case, "agent", "review").startswith(prompt(case, "agent", "standard"))
