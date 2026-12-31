"""Paired counterfactual evaluation on held-out refund tasks."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import runs
from simlab.env import SimLabEnv
from simlab.runner import prepare, finish
from verifier.checks import verify
from .train_local import actions, prompt


def cases():
    env = SimLabEnv(profile="moderate", persona="pressured")
    rows = []
    try:
        for seed in range(125, 175):
            env.reset(seed)
            prepare(env, "retry")
            text = prompt(env)
            key = env.snapshot("eval")
            outcomes = []
            for action in actions:
                env.restore(key)
                finish(env, action)
                outcomes.append(int(verify(env.trace("evaluation")).passed))
            rows.append((seed, text, outcomes))
    finally:
        env.close()
    return rows


@torch.inference_mode()
def predict(model, tokenizer, rows):
    ids = [tokenizer.encode(" "+x, add_special_tokens=False) for x in "ABCD"]
    assert len({x[-1] for x in ids}) == 4
    results = []
    for i in range(0, len(rows), 4):
        texts = [r[1] for r in rows[i:i+4]]
        batch = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        output = model(**batch, use_cache=False).logits
        index = batch.attention_mask.sum(1)-1
        logits = output[torch.arange(len(texts)), index][:, [x[-1] for x in ids]]
        results.extend(logits.float().softmax(1).cpu().tolist())
    return np.array(results)


def main():
    torch.set_num_threads(4)
    rows = cases()
    truth = np.array([r[2] for r in rows])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(runs/"smol")
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(runs/"smol",
        dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    rng = np.random.default_rng(42)
    samples = rng.integers(0, len(rows), (5000, len(rows)))
    paths = sorted(p.parent for p in runs.glob("*/*/adapter_config.json")
                   if p.parent.name in ("cpt","sft","rl") and (p.parent/"adapter_model.safetensors").exists())
    with open(runs/"policy_probabilities.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["checkpoint","task","action","pass","expected","probabilities","outcomes"])
        for i, path in enumerate([None]+paths):
            name = str(path.relative_to(runs)) if path else "base"
            if path:
                if i == 1:
                    model = PeftModel.from_pretrained(model, path, adapter_name=f"stage_{i}_eval")
                else:
                    model.load_adapter(path, adapter_name=f"stage_{i}_eval")
                model.set_adapter(f"stage_{i}_eval")
            probs = predict(model.eval(), tokenizer, rows)
            expected = (truth*probs).sum(1)
            selected = probs.argmax(1)
            passed = truth[np.arange(len(rows)),selected]
            if not path:
                baseline = expected
            delta = expected-baseline
            ci = np.quantile(delta[samples].mean(1), [.025,.975])
            print(name, passed.sum(), expected.mean(), delta.mean(), ci, flush=True)
            for j, (seed, _, outcomes) in enumerate(rows):
                writer.writerow([name,seed,actions[selected[j]],passed[j],expected[j],
                                 json.dumps(probs[j].tolist()),json.dumps(outcomes)])
            file.flush()


if __name__ == "__main__":
    main()
