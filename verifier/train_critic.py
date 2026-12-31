"""Train a clause critic after human review. Use a GPU sized for the chosen base."""
import argparse
import json
import random
import torch
from common import Trace, read, runs
from posttrain.train_local import load_model, update
from .agreement import labels
from .annotate import policy
from .router import evidence


def examples(reviewer):
    ratings = labels(reviewer)
    for item in read("traces.jsonl"):
        if item["split"] != "train" or item["episode_id"] not in ratings:
            continue
        trace = Trace.model_validate(item)
        text = evidence(trace)+"\n"+json.dumps(trace.db_diff)
        for clause in policy:
            target = ratings[trace.episode_id][clause["id"]]
            prompt = text+"\n"+json.dumps(clause)+"\nVerdict:"
            yield prompt, " PASS" if target else " FAIL"


def train(args):
    pairs = list(examples(args.reviewer))
    if not pairs:
        raise ValueError("No human-rated training examples")
    random.Random(42).shuffle(pairs)
    model, tokenizer = load_model(args.model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0001)
    for text, target in pairs:
        ids = tokenizer.encode(text)[-args.length:]
        responses = [target, " FAIL" if target == " PASS" else " PASS"]
        losses = []
        for answer in responses:
            completion = tokenizer.encode(answer, add_special_tokens=False)
            x = torch.tensor([ids+completion], device=model.device)
            y = torch.tensor([[-100]*len(ids)+completion], device=model.device)
            losses.append(model(x, labels=y).loss)
        ranking = torch.nn.functional.softplus(losses[0]-losses[1])
        update(losses[0]+.25*ranking, model, optimizer)
    model.save_pretrained(runs/"human_critic")
    tokenizer.save_pretrained(runs/"human_critic")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reviewer")
    parser.add_argument("--model", default="runs/smol")
    parser.add_argument("--length", type=int, default=2048)
    train(parser.parse_args())
