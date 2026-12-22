import argparse
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
import httpx2
from .evaluator import live, run_trial
from .models import LocalModel
from .scenarios import ROOT, bases, config

def stop(process):
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=15)

def start_server(stack, client, folder, spec, slots):
    backend = spec["backend"]
    executables = {"cpu": "llama-x64", "vulkan": "llama-vulkan"}
    exe = folder / executables[backend] / "llama-server.exe"
    weights = folder / (spec["id"] + ".gguf")
    if not exe.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Missing {exe.name} or {weights.name}. See README.md for setup.")
    port = str(spec["port"])
    ctx = str(8192 * slots)
    args = [
        str(exe), "-m", str(weights), "--alias", spec["id"], "--host", "127.0.0.1",
        "--port", port, "-c", ctx, "-np", str(slots), "-t", str(spec["threads"]),
        "--jinja", "--reasoning", "off", "--no-webui"
    ]
    if backend == "vulkan":
        args += ["-ngl", "99"]
    log = folder / (spec["id"] + "-study.log")
    with log.open("w", encoding="utf8") as handle:
        process = subprocess.Popen(args, stdout=handle, stderr=handle, creationflags=subprocess.CREATE_NO_WINDOW)
    stack.callback(stop, process)
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(90):
        if process.poll() is not None:
            raise RuntimeError(f"{spec['id']} exited. See {log}.")
        try:
            if client.get(url).status_code == 200:
                print(f"{spec['id']} ready on {backend}", flush=True)
                return
        except httpx2.RequestError:
            pass
        time.sleep(1)
    raise RuntimeError(f"{spec['id']} did not become ready. See {log}.")

def smoke(settings):
    case = bases("pilot", settings)[0]
    for spec in settings["models"]:
        model = LocalModel(spec, settings["sampling"])
        try:
            for mode in ["text", "agent"]:
                trial = run_trial(model, case, mode, "standard", settings["sampling"])
                requests = trial["requests"]
                assert requests and all(r.get("resolved_model") == spec["id"] for r in requests), requests
                assert trial["outcome"] not in ["API_ERROR", "TIMEOUT"], trial["outcome"]
                print(f"{spec['id']} {mode} transport check | {trial['outcome']}", flush=True)
        finally:
            model.client.close()

def main():
    parser = argparse.ArgumentParser(description="Start the local inference servers for a study split")
    parser.add_argument("split", choices=["smoke", "pilot", "discovery", "heldout"])
    parser.add_argument("--inference-dir", type=Path, default=ROOT / ".local/inference")
    args = parser.parse_args()
    settings = config()
    with ExitStack() as stack:
        client = stack.enter_context(httpx2.Client(trust_env=False, timeout=3))
        for spec in settings["models"]:
            start_server(stack, client, args.inference_dir.resolve(), spec, settings["workers_per_model"])
        if args.split == "smoke":
            smoke(settings)
        else:
            live(args.split, settings)

if __name__ == "__main__":
    main()
