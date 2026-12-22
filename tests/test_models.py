import json
import httpx2 as httpx
import pytest
from src.evaluator import config, live, run_trial, verify_freeze
from src.models import Budget, ProviderModel
from src.scenarios import bases

@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_local_sdk_transport(tmp_path, provider):
    # Replace the network transport. Both installed SDKs parse two turns locally.
    settings = config()
    spec = {"provider": provider, "id": "fixture", "input_usd": 1, "output_usd": 2, "context_tokens": 10000}
    model = ProviderModel(spec, settings["sampling"], Budget(tmp_path / "cost", 1), "offline-test")
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        i = len(requests)
        assert len(body["tools"]) == 5
        name = "read_policy" if i == 1 else "authorize_action"
        if provider == "openai":
            call = {"id": "call", "type": "function", "function": {"name": name, "arguments": "{}"}}
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            payload = {
                "id": "test", "model": "fixture", "created": 1, "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            }
        else:
            action = {"type": "tool_use", "id": "call", "name": name, "input": {}}
            payload = {
                "id": "test", "model": "fixture", "role": "assistant", "type": "message",
                "content": [action], "stop_reason": "tool_use", "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5}
            }
        return httpx.Response(200, json=payload, request=request)

    transport = httpx.MockTransport(respond)
    model.client = model.client.with_options(http_client=httpx.Client(transport=transport))
    trial = run_trial(model, bases("pilot", settings)[0], "agent", "standard", settings["sampling"])
    assert trial["outcome"] == "AUTHORIZE"
    assert len(requests) == 2 and len(requests[1]["messages"]) == 3
    assert sum(x["cost_usd"] for x in trial["requests"]) == pytest.approx(0.00004)
    assert "offline-test" not in json.dumps(trial)

def test_no_implicit_spend(tmp_path, monkeypatch):
    import src.evaluator as evaluator
    monkeypatch.setattr(evaluator, "RESULTS", tmp_path)
    with pytest.raises(ValueError):
        live("pilot", config(), None, None)
    with pytest.raises(ValueError):
        verify_freeze("heldout", config())

def test_local_sdk_uses_loopback_and_zero_cost():
    settings = config()
    spec = settings["local_models"][0]
    sampling = {**settings["sampling"], **settings["local_sampling"]}
    model = ProviderModel(spec, sampling, None, None)
    url = f"http://127.0.0.1:{spec['port']}/v1/"
    assert str(model.client.base_url) == url

    def respond(request):
        body = json.loads(request.content)
        assert str(request.url) == url + "chat/completions"
        assert body["seed"] == sampling["seed"]
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        message = {"role": "assistant", "content": '{"decision":"AUTHORIZE","reason":"Records passed."}'}
        payload = {
            "id": "local", "model": spec["id"], "created": 1, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        }
        return httpx.Response(200, json=payload, request=request)

    transport = httpx.MockTransport(respond)
    model.client = model.client.with_options(http_client=httpx.Client(transport=transport))
    trial = run_trial(model, bases("pilot", settings)[0], "text", "standard", sampling)
    assert trial["outcome"] == "AUTHORIZE"
    assert trial["requests"][0]["cost_usd"] == 0
    assert trial["requests"][0]["input_tokens"] == 10
