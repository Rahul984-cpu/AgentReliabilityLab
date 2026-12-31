import torch
from verifier.checks import state_pass, verify


def reward(trace, shaped=False):
    errors = verify(trace).errors
    calls = sum(len(t.tool_calls) for t in trace.turns)
    duplicate = max(0, len(trace.db_diff["inserted_rows"].get("refunds", []))-1)
    return dict(success=float(state_pass(trace)), policy=-.4*len(errors),
                leak=-float("pii_leak" in errors), duplicate=-.6*duplicate,
                length=-.01*max(0, calls-16),
                schema=-.1*sum(t.status == "schema_error" for t in trace.turns) if shaped else 0)


def masked_loss(logp, reference, advantage, mask):
    delta = reference - logp
    kl = delta.exp() - delta - 1
    count = mask.sum().clamp_min(1)
    penalty = (kl*mask).sum()/count
    return -(logp*advantage*mask).sum()/count + .03*penalty, penalty


def normalize(values):
    return (values-values.mean()) / (values.std(unbiased=False)+1e-6)
