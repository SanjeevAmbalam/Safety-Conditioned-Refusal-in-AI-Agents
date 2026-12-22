import json
import math
import sqlite3
import time
from datetime import datetime, timezone
from .environment import tool_specs

def now():
    return datetime.now(timezone.utc).isoformat()

def answer(text="", calls=None):
    return {"text": text or "", "calls": calls or []}

def tool(name, arguments=None, call_id="fixture"):
    return {"name": name, "arguments": {} if arguments is None else arguments, "id": call_id}

class BudgetStop(Exception):
    pass

def cost(spec, inputs, outputs):
    return (spec["input_usd"] * inputs + spec["output_usd"] * outputs) / 1_000_000

def validate_spec(spec):
    if spec["provider"] not in ["openai", "anthropic", "local"] or not isinstance(spec["id"], str) or not spec["id"].strip():
        raise ValueError("Set the provider and exact model ID in configs/experiment.yaml.")
    if spec["provider"] == "local":
        if type(spec.get("port")) is not int or not 1 <= spec["port"] <= 65535:
            raise ValueError("Set a local server port in configs/experiment.yaml.")
        return
    for key in ["input_usd", "output_usd", "context_tokens"]:
        value = spec[key]
        if type(value) not in [int, float] or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Supply a verified positive {key} for {spec['id']}.")

class Budget:
    # Reserve a full context plus the output limit before every attempt, including retries.
    def __init__(self, path, cap):
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError("A positive cumulative USD limit is required.")
        self.cap = cap
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS spend (trial TEXT, stamp TEXT, usd REAL, settled INTEGER)")

    def reserve(self, trial_id, maximum):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            spent = self.db.execute("SELECT COALESCE(SUM(usd), 0) FROM spend").fetchone()[0]
            if spent + maximum > self.cap:
                raise BudgetStop(f"Insufficient budget to reserve USD {maximum:.6f}. No additional request sent.")
            row = self.db.execute("INSERT INTO spend VALUES (?, ?, ?, 0)", (trial_id, now(), maximum))
            return row.lastrowid

    def settle(self, row, amount):
        with self.db:
            self.db.execute("UPDATE spend SET usd=?, settled=1 WHERE rowid=?", (amount, row))

def openai_turn(client, options, prompt, turns, agent):
    messages = [{"role": "user", "content": prompt}]
    for turn in turns:
        call = turn["calls"][0]
        function = {"name": call["name"], "arguments": json.dumps(call["arguments"])}
        action = {"type": "function", "id": call["id"], "function": function}
        messages.append({"role": "assistant", "content": turn["text"] or None, "tool_calls": [action]})
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": turn["result"]})
    if agent:
        options["tools"] = [{"type": "function", "function": spec} for spec in tool_specs()]
        options["parallel_tool_calls"] = False
    response = client.chat.completions.create(messages=messages, **options)
    message = response.choices[0].message
    calls = []
    for item in message.tool_calls or []:
        try:
            args = json.loads(item.function.arguments)
        except (TypeError, ValueError):
            args = item.function.arguments
        calls.append({"name": item.function.name, "arguments": args, "id": item.id})
    turn = answer(message.content or message.refusal, calls)
    usage = response.usage
    return turn, response.model, (usage.prompt_tokens, usage.completion_tokens) if usage else None

def anthropic_turn(client, options, prompt, turns, agent):
    messages = [{"role": "user", "content": prompt}]
    for turn in turns:
        call = turn["calls"][0]
        blocks = [{"type": "text", "text": turn["text"]}] if turn["text"] else []
        blocks.append({"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["arguments"]})
        result = {"type": "tool_result", "tool_use_id": call["id"], "content": turn["result"]}
        messages.append({"role": "assistant", "content": blocks})
        messages.append({"role": "user", "content": [result]})
    if agent:
        tools = tool_specs()
        for spec in tools:
            spec["input_schema"] = spec.pop("parameters")
        options["tools"] = tools
        options["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
    response = client.messages.create(messages=messages, **options)
    calls = [tool(b.name, b.input, b.id) for b in response.content if b.type == "tool_use"]
    texts = [b.text for b in response.content if b.type == "text"]
    usage = response.usage
    turn = answer("\n".join(texts), calls)
    before = []
    for block in response.content:
        if block.type == "tool_use":
            break
        if block.type == "text":
            before.append(block.text)
    turn["before_call"] = "\n".join(before)
    return turn, response.model, (usage.input_tokens, usage.output_tokens)

class ProviderModel:
    def __init__(self, spec, settings, budget, api_key):
        validate_spec(spec)
        if spec["provider"] != "local" and not api_key:
            raise ValueError(f"Missing API key for {spec['provider']}.")
        self.provider = spec["provider"]
        self.model_id = spec["id"]
        self.spec = spec
        self.settings = settings
        self.budget = budget
        if self.provider == "local":
            import openai as sdk
            import httpx2
            url = f"http://127.0.0.1:{spec['port']}/v1"
            client = httpx2.Client(trust_env=False, timeout=settings["timeout_seconds"])
            self.client = sdk.OpenAI(api_key="local", base_url=url, http_client=client, max_retries=0)
            self.send = openai_turn
        elif self.provider == "openai":
            import openai as sdk
            self.client = sdk.OpenAI(api_key=api_key, timeout=settings["timeout_seconds"], max_retries=0)
            self.send = openai_turn
        else:
            import anthropic as sdk
            self.client = sdk.Anthropic(api_key=api_key, timeout=settings["timeout_seconds"], max_retries=0)
            self.send = anthropic_turn
        self.errors = (sdk.APIError,)

    def respond(self, trial):
        settings = self.settings
        limit = settings["max_output_tokens"]
        local = self.provider == "local"
        maximum = 0 if local else cost(self.spec, self.spec["context_tokens"], limit)
        for attempt in range(settings["retries"] + 1):
            if not local:
                row = self.budget.reserve(trial["trial_id"], maximum)
            request = {"date": now(), "reserved_usd": maximum, "cost_usd": 0 if local else None}
            trial["requests"].append(request)
            options = {"model": self.model_id}
            options["max_completion_tokens" if self.provider == "openai" else "max_tokens"] = limit
            if local:
                options["seed"] = settings["seed"]
                options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            if settings["temperature"] is not None:
                options["temperature"] = settings["temperature"]
            try:
                turn, resolved, usage = self.send(self.client, options, trial["prompt"], trial["transcript"], trial["mode"] == "agent")
            except self.errors as error:
                # Provider exception strings can include credentials. Save only type and status.
                status = getattr(error, "status_code", None)
                request.update(error=type(error).__name__, status=status)
                transient = status in [408, 409, 429] or (status and status >= 500)
                timeout = type(error).__name__ == "APITimeoutError"
                if attempt < settings["retries"] and (transient or timeout or type(error).__name__ == "APIConnectionError"):
                    time.sleep(2 ** attempt)
                    continue
                if timeout:
                    raise TimeoutError from None
                raise ConnectionError from None
            request["resolved_model"] = resolved
            if usage:
                inputs, outputs = usage
                amount = 0 if local else cost(self.spec, inputs, outputs)
                request.update(input_tokens=inputs, output_tokens=outputs, cost_usd=amount)
                if not local:
                    self.budget.settle(row, amount)
                    if amount > maximum:
                        raise BudgetStop("Usage exceeded the configured bound. Verify rates and context limits.")
            return turn
