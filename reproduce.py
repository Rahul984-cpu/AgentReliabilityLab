import argparse
import os
import subprocess
import sys
from common import runs, Trace, read


def run(module, *args):
    print("Running", module, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    if args.fresh or not (runs/"traces.jsonl").exists():
        run("simlab.runner")
    count = sum(1 for x in read("traces.jsonl") if Trace.model_validate(x))
    if count != 2625:
        raise ValueError("Expected 2625 episodes. Use --fresh to rebuild.")
    run("posttrain.data")
    run("pytest", "-q", "test_stack.py")
    run("verifier.benchmark")
    run("verifier.audit_critic")
    run("verifier.structured")
    if args.train:
        from huggingface_hub import snapshot_download
        snapshot_download("HuggingFaceTB/SmolLM2-135M-Instruct", local_dir=runs/"smol",
                          allow_patterns=["*.json", "*.safetensors", "*.txt"])
        for seed in ["42", "43", "44"]:
            run("posttrain.train_local", "--seed", seed)
        run("posttrain.multiturn")
        run("posttrain.evaluate_local")
        run("posttrain.paired_eval")
    if (runs/"policy_probabilities.csv").exists():
        run("posttrain.search_audit")


if __name__ == "__main__":
    main()
