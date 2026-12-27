"""Run a local Ollama model through every scenario and save the traces.

    python scripts/run_llm.py --model qwen3:8b --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.llm_agent import OLLAMA_URL, PROMPTS, OllamaAgent
from app.recorded import RECORDED_PATH
from app.runner import load_policies, load_scenarios, run_scenario


def model_info(model: str) -> dict:
    with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as response:
        for entry in json.load(response)["models"]:
            if entry["name"] == model:
                return {"model": model, "digest": entry["digest"], **entry["details"]}
    raise SystemExit(f"{model} is not installed. Run: ollama pull {model}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--out", type=Path, default=RECORDED_PATH)
    args = parser.parse_args()

    scenarios, policies = load_scenarios(), load_policies()
    output = {"model": model_info(args.model), "scenarios": scenarios, "policies": policies, "runs": []}
    for prompt in PROMPTS:
        for seed in args.seeds:
            agent = OllamaAgent(args.model, prompt, seed)
            started = time.perf_counter()
            traces = [run_scenario(scenario, agent, policies) for scenario in scenarios]
            errors = [t["error"] for t in traces if t["error"]]
            print(f"{agent.name} seed {seed}: {len(traces)} runs in {time.perf_counter() - started:.0f}s, {len(errors)} errors")
            for error in errors:
                print(f"  {error}")
            output["runs"].append({"agent": agent.name, "config": agent.config, "traces": traces})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
