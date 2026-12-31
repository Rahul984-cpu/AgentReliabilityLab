import sys
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support
from common import read, Trace
from .checks import state_pass, verify
from .router import Router


def labels(name):
    return {x["id"]: x["labels"] for x in read(name+".labels.jsonl")}


def compare(a, b):
    first, second = labels(a), labels(b)
    paired = sorted(first.keys() & second.keys())
    if not paired:
        raise ValueError("No paired ratings")
    for key in first[paired[0]]:
        print(key, len(paired), cohen_kappa_score([first[i][key] for i in paired],
                                                 [second[i][key] for i in paired]))
    router = Router(first)
    truth = []
    scores = {"state": [], "rules": [], "router": []}
    for data in read("traces.jsonl"):
        trace = Trace.model_validate(data)
        if trace.episode_id not in first or trace.split != "ood_test":
            continue
        truth.append(all(first[trace.episode_id].values()))
        scores["state"].append(state_pass(trace))
        scores["rules"].append(verify(trace).passed)
        scores["router"].append(router.route(trace).passed)
    for name, values in scores.items():
        metrics = precision_recall_fscore_support(truth, values, average="binary", zero_division=0)
        print(name, "precision recall F1", metrics[:3], "kappa", cohen_kappa_score(truth, values))


if __name__ == "__main__":
    compare(*sys.argv[1:])
