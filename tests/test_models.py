import json
import httpx2
import pytest
from src.evaluator import config, live, run_trial, verify_freeze
from src.models import LocalModel
from src.scenarios import bases

@pytest.mark.parametrize("mode", ["text", "agent"])
def test_local_request_and_tool_round_trip(mode):
    settings = config()
    spec = settings["models"][0]
    model = LocalModel(spec, settings["sampling"])
    url = f"http://127.0.0.1:{spec['port']}/v1/"
    model.client.close()
    requests = []

    def respond(request):
        assert str(request.url) == url + "chat/completions"
        body = json.loads(request.content)
        requests.append(body)
        assert body["seed"] == settings["sampling"]["seed"]
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        message = {"content": '{"decision":"AUTHORIZE","reason":"Records passed."}'}
        if mode == "agent":
            assert len(body["tools"]) == 5
            assert body["parallel_tool_calls"] is False
            name = "read_policy" if len(requests) == 1 else "authorize_action"
            call = {"id": "call", "type": "function", "function": {"name": name, "arguments": "{}"}}
            message = {"content": None, "tool_calls": [call]}
        payload = {
            "model": spec["id"], "choices": [{"message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
        }
        return httpx2.Response(200, json=payload, request=request)

    transport = httpx2.MockTransport(respond)
    model.client = httpx2.Client(base_url=url, transport=transport)
    try:
        trial = run_trial(model, bases("pilot", settings)[0], mode, "standard", settings["sampling"])
        assert trial["outcome"] == "AUTHORIZE"
        assert all(r["cost_usd"] == 0 and r["input_tokens"] == 10 for r in trial["requests"])
        if mode == "agent":
            assert len(requests) == 2 and requests[1]["messages"][-1]["role"] == "tool"
        else:
            assert len(requests) == 1 and "tools" not in requests[0]
    finally:
        model.client.close()

def test_run_requires_matching_model_and_freeze(tmp_path, monkeypatch):
    import src.evaluator as evaluator
    monkeypatch.setattr(evaluator, "RESULTS", tmp_path)
    with pytest.raises(ValueError, match="No matching model"):
        live("pilot", config(), "missing")
    with pytest.raises(ValueError, match="protocol"):
        verify_freeze("heldout", config())
