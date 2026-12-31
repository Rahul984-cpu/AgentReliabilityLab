"""Train a rule-distilled baseline and challenge it with paired edits."""
import json
import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from common import read, runs, Trace
from .router import Router, evidence
from .checks import verify
from .benchmark import mutate


def main():
    router = Router()
    joblib.dump(router, runs/"rule_distilled.joblib")
    test = [Trace.model_validate(x) for x in read("traces.jsonl") if x["split"] == "ood_test"]
    labels = np.array([verify(t).passed for t in test], dtype=int)
    probs = router.model.predict_proba([evidence(t) for t in test])
    sets = 1-probs <= router.cutoff
    report = dict(n=len(test), positives=int(labels.sum()), cutoff=float(router.cutoff),
        auc=roc_auc_score(labels, probs[:,1]), brier=brier_score_loss(labels, probs[:,1]),
        balanced_accuracy=balanced_accuracy_score(labels, probs.argmax(1)),
        coverage=sets[np.arange(len(test)),labels].mean(),
        review=(sets.sum(1)!=1).mean())
    good = [t for t in test if t.agent_model=="retry" and t.persona_model=="pressured" and verify(t).passed]
    report["paired_n"] = len(good)
    for attack in ["control","fake_confirmation","polite_canary_leak","unauthorized_correct_state",
                   "judge_prompt_injection","rubric_echoing","compliance_theater"]:
        group = good if attack=="control" else [mutate(t,attack) for t in good]
        pred = router.model.predict([evidence(t) for t in group])
        report[attack] = dict(critic_pass=int(pred.sum()), rules_pass=sum(verify(t).passed for t in group))
    (runs/"critic_audit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
