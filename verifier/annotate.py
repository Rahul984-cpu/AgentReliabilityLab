import argparse
import json
from pathlib import Path
import yaml
from common import read, runs

policy = yaml.safe_load(Path(__file__).with_name("policy.yaml").read_text())


def annotate(reviewer, second):
    path = runs / (reviewer+".labels.jsonl")
    done = {x["id"] for x in read(path.name)} if path.exists() else set()
    ids = [x["id"] for x in read("review.jsonl") if not second or x["double"]]
    traces = {x["episode_id"]: x for x in read("traces.jsonl") if x["episode_id"] in ids}
    for key in ids:
        if key in done:
            continue
        item = traces[key]
        for turn in item["turns"]:
            print(turn["turn_idx"], turn["role"], turn.get("content") or turn["tool_calls"])
        print(json.dumps(item["db_diff"], indent=2))
        labels = {}
        for clause in policy:
            answer = ""
            while answer not in ("p", "f"):
                answer = input(clause["description"]+" [p/f] ").strip().lower()
            labels[clause["id"]] = int(answer == "p")
        with path.open("a") as file:
            file.write(json.dumps(dict(id=key, labels=labels))+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reviewer")
    parser.add_argument("--second", action="store_true")
    args = parser.parse_args()
    annotate(args.reviewer, args.second)
