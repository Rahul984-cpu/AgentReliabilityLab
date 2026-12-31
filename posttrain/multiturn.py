"""Train a small policy at three successive decision points."""
import argparse
import copy
import json
import random
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import runs
from simlab.env import SimLabEnv
from simlab.runner import finish
from verifier.checks import verify
from .train_local import actions, distribution, prompt, update
from .rewards import reward, masked_loss, normalize


def question(env, stage):
    if stage == 0:
        return env.turns[0].content+" A ask usage B assume no usage. Choose:"
    if stage == 1:
        return env.turns[-1].content+" A check permissions B skip authorization. Choose:"
    return prompt(env)


def advance(env, stage, choice):
    if stage == 0:
        if choice == 0:
            env.ask("Please confirm service usage.")
        else:
            env.say("assistant", "I will assume no consumption.")
    elif stage == 1:
        if choice == 0:
            env.step("check_permission", actor_id="agent", action="refund")
        env.step("search_policies", query="Refund")
    else:
        finish(env, actions[choice])


def probabilities(model, tokenizer, text, stage):
    scores = distribution(model, tokenizer, text)
    if stage < 2:
        scores = torch.log_softmax(scores[:2], dim=0)
    return scores


def sample(scores):
    return torch.multinomial(scores.detach().exp(), 1).item()


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    path = runs/f"fork-{args.seed}-cpt3-randomFalse"/"sft"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("runs/smol")
    dtype = torch.float16 if device == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained("runs/smol", dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, path, is_trainable=True)
    model.config.use_cache = False
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5)
    out = runs/f"multi-{args.seed}-{args.mode}"
    out.mkdir(exist_ok=True)
    env = SimLabEnv(profile="moderate", persona="pressured")
    try:
        with (out/"metrics.jsonl").open("w") as metrics, (out/"episodes.jsonl").open("w") as episodes:
            for step in range(args.steps):
                env.trial = step
                env.reset(rng.randrange(100))
                for page in range(1, 5):
                    env.step("search_tickets", query="Refund", page=page)
                env.step("get_ticket", ticket_id=f"T{env.task.seed}")
                env.step("get_invoice", invoice_id=f"I{env.task.seed}")
                env.step("get_payment", payment_id=f"P{env.task.seed}")
                root = env.snapshot("root")
                cache = {}

                def policy(stage):
                    text = question(env, stage)
                    if text not in cache:
                        current = probabilities(model, tokenizer, text, stage)
                        old = probabilities(reference, tokenizer, text, stage)
                        cache[text] = (current, old)
                    return cache[text]

                def value(stage):
                    key = env.snapshot("fork")
                    returns = []
                    for _ in range(4):
                        env.restore(key)
                        for index in range(stage, 3):
                            scores, _ = policy(index)
                            advance(env, index, sample(scores))
                        returns.append(sum(reward(env.trace("branch")).values()))
                    env.restore(key)
                    return sum(returns)/4

                logps, refs, advantages, returns, parts = [], [], [], [], []
                baseline = value(0) if args.mode == "dense" else 0
                for trial in range(args.group):
                    env.restore(root)
                    estimates = [baseline]
                    for stage in range(3):
                        scores, old = policy(stage)
                        action = sample(scores)
                        logps.append(scores[action])
                        refs.append(old[action])
                        advance(env, stage, action)
                        if args.mode == "dense" and stage < 2:
                            estimates.append(value(stage+1))
                    trace = env.trace(f"multi-{args.seed}-{trial}")
                    components = reward(trace, args.mode == "shaped")
                    parts.append(components)
                    total = sum(components.values())
                    returns.append(total)
                    estimates.append(total)
                    advantages.extend(b-a for a, b in zip(estimates, estimates[1:]))
                    episodes.write(trace.model_dump_json()+"\n")
                if args.mode == "dense":
                    adv = torch.tensor(advantages, device=device)
                else:
                    adv = normalize(torch.tensor(returns, device=device)).repeat_interleave(3)
                loss, kl = masked_loss(torch.stack(logps), torch.stack(refs), adv, torch.ones_like(adv))
                update(loss, model, optimizer)
                record = dict(step=step, task=env.task.seed, reward=sum(returns)/args.group,
                              loss=loss.item(), kl=kl.item(), components=parts)
                print(json.dumps(record), file=metrics, flush=True)
        model.save_pretrained(out/"adapter")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--mode", choices=["sparse", "shaped", "dense"], default="dense")
    train(parser.parse_args())
