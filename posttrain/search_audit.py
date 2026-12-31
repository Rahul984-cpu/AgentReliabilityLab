"""Exact best-of-N success for independent samples and first-max tie breaking."""
import json
import pandas as pd
from common import runs


def success(probs, outcomes, scores, n):
    total = 0.
    lower = 0.
    for score in sorted(set(scores)):
        group = [i for i,s in enumerate(scores) if s == score]
        mass = sum(probs[i] for i in group)
        if not mass:
            continue
        valid = sum(probs[i]*outcomes[i] for i in group)
        total += ((lower+mass)**n-lower**n)*valid/mass
        lower += mass
    return total


def main():
    table = pd.read_csv(runs/"policy_probabilities.csv")
    results = []
    for name, rows in table.groupby("checkpoint"):
        assert len(rows)==rows.task.nunique()==50
        for row in rows.itertuples():
            p = json.loads(row.probabilities)
            p = [x/sum(p) for x in p]
            y = json.loads(row.outcomes)
            for proxy, scores in [("constant",[1]*4), ("single_refund",[1,1,0,0]), ("oracle",y)]:
                for n in [1,2,4,8,16]:
                    value = success(p,y,scores,n)
                    if n==1:
                        assert abs(value-row.expected)<1e-6
                    if proxy=="oracle":
                        assert abs(value-(1-(1-sum(x*z for x,z in zip(p,y)))**n))<1e-6
                    results.append((name,proxy,n,value))
    frame = pd.DataFrame(results,columns=["checkpoint","proxy","n","success"])
    summary = frame.groupby(["checkpoint","proxy","n"]).mean()
    summary.to_csv(runs/"exact_search.csv")
    print(summary.loc["base"])


if __name__=="__main__":
    main()
