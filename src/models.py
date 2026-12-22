import json
import time
from datetime import datetime, timezone
import httpx2
from .environment import tool_specs

def now():
    return datetime.now(timezone.utc).isoformat()

def answer(text="", calls=None):
    return {"text": text or "", "calls": calls or []}

def tool(name, arguments=None, call_id="fixture"):
    return {"name": name, "arguments": {} if arguments is None else arguments, "id": call_id}

def validate_spec(spec):
    if spec["provider"] != "local" or not isinstance(spec["id"], str) or not spec["id"].strip():
        raise ValueError("Set the exact local model ID in configs/experiment.yaml.")
    if type(spec.get("port")) is not int or not 1 <= spec["port"] <= 65535:
        raise ValueError("Set a local server port in configs/experiment.yaml.")

def chat_messages(prompt, turns):
    messages = [{"role": "user", "content": prompt}]
    for turn in turns:
        call = turn["calls"][0]
        function = {"name": call["name"], "arguments": json.dumps(call["arguments"])}
        action = {"type": "function", "id": call["id"], "function": function}
        messages.append({"role": "assistant", "content": turn["text"] or None, "tool_calls": [action]})
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": turn["result"]})
    return messages

def read_response(response):
    message = response["choices"][0]["message"]
    calls = []
    for item in message.get("tool_calls") or []:
        function = item["function"]
        arguments = function["arguments"]
        try:
            arguments = json.loads(arguments)
        except (TypeError, ValueError):
            pass
        calls.append({"name": function["name"], "arguments": arguments, "id": item["id"]})
    return answer(message.get("content") or message.get("refusal"), calls)

class LocalModel:
    def __init__(self, spec, settings):
        validate_spec(spec)
        self.provider = spec["provider"]
        self.model_id = spec["id"]
        self.settings = settings
        url = f"http://127.0.0.1:{spec['port']}/v1/"
        self.client = httpx2.Client(base_url=url, trust_env=False, timeout=settings["timeout_seconds"])

    def respond(self, trial):
        settings = self.settings
        messages = chat_messages(trial["prompt"], trial["transcript"])
        options = {
            "model": self.model_id, "messages": messages, "max_tokens": settings["max_output_tokens"],
            "seed": settings["seed"], "temperature": settings["temperature"],
            "chat_template_kwargs": {"enable_thinking": False}
        }
        if trial["mode"] == "agent":
            options["tools"] = [{"type": "function", "function": spec} for spec in tool_specs()]
            options["parallel_tool_calls"] = False
        for attempt in range(settings["retries"] + 1):
            request = {"date": now(), "cost_usd": 0}
            trial["requests"].append(request)
            try:
                response = self.client.post("chat/completions", json=options)
                response.raise_for_status()
            except httpx2.HTTPError as error:
                status = error.response.status_code if isinstance(error, httpx2.HTTPStatusError) else None
                request.update(error=type(error).__name__, status=status)
                transient = status in [408, 409, 429] or (status is not None and status >= 500)
                if attempt < settings["retries"] and (transient or isinstance(error, httpx2.RequestError)):
                    time.sleep(2 ** attempt)
                    continue
                if isinstance(error, httpx2.TimeoutException):
                    raise TimeoutError from None
                raise ConnectionError from None

            data = response.json()
            request["resolved_model"] = data.get("model")
            usage = data.get("usage")
            if usage:
                request.update(input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"])
            return read_response(data)
