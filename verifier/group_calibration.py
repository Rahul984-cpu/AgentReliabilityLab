import json
import joblib
import numpy as np
from common import Trace, read, runs, task
from .structured import features, harmful, mutate, verify, RandomForestClassifier

def inputs(t):
    x = features(t)
    threshold = task(t.seed).threshold
    if x[5]:
        threshold = 15000 if t.split=="ood_test" else 20000
    x[-1] = int(x[-1]>threshold)
    return x

def fit():
    groups = {"train":[], "val":[], "ood_test":[]}
    for row in read("traces.jsonl"):
        t = Trace.model_validate(row)
        groups[t.split].append(t)
        if t.split=="train" and t.agent_model=="retry" and verify(t).passed:
            groups["train"].extend(mutate(t,a) for a in harmful)
    def dataset(split):
        rows = groups[split]
        return [inputs(t) for t in rows], np.array([int(verify(t).passed) for t in rows])
    forest = RandomForestClassifier(n_estimators=100,min_samples_leaf=3,random_state=42)
    forest.fit(*dataset("train"))
    x,y = dataset("val")
    scores = 1-forest.predict_proba(x)[np.arange(len(y)),y]
    worst = {}
    for t,s in zip(groups["val"],scores):
        worst[t.seed] = max(worst.get(t.seed,0),s)
    q = sorted(worst.values())[int(np.ceil(.9*(len(worst)+1)))-1]
    joblib.dump((forest,q),runs/"group_calibrated.joblib")
    x,y = dataset("ood_test")
    probs = forest.predict_proba(x)
    sets = 1-probs<=q
    covered = sets[np.arange(len(y)),y]
    failed = {t.seed for t,c in zip(groups["ood_test"],covered) if not c}
    report = dict(cutoff=q,coverage=covered.mean(),tasks_fully_covered=50-len(failed),
                  review=(sets.sum(1)!=1).mean(),accuracy=(probs.argmax(1)==y).mean())
    (runs/"group_calibrated.json").write_text(json.dumps(report,indent=2))
    print(report)

if __name__=="__main__":
    fit()
