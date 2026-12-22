import argparse
from contextlib import ExitStack
import httpx2
from src.evaluator import live, verify_freeze
from src.local_servers import start_server
from src.scenarios import ROOT, config

def main():
    parser = argparse.ArgumentParser(description="Run one model at a time on the shared Vulkan device")
    parser.add_argument("split", choices=["pilot", "discovery", "heldout"])
    parser.add_argument("--model", help="Run only the selected local model")
    args = parser.parse_args()
    settings = config()
    if args.split != "pilot":
        verify_freeze(args.split, settings)
    models = [spec for spec in settings["models"] if not args.model or spec["id"] == args.model]
    if not models:
        parser.error("No matching local model.")

    slots = settings["workers_per_model"]
    folder = ROOT / ".local/inference"
    with httpx2.Client(trust_env=False, timeout=3) as client:
        for base in models:
            spec = {**base, "backend": "vulkan", "threads": 3}
            with ExitStack() as stack:
                start_server(stack, client, folder, spec, slots)
                live(args.split, settings, model_id=spec["id"])

if __name__ == "__main__":
    main()
