import asyncio
import base64
import pytest
from common import task
from simlab.env import SimLabEnv
from simlab.runner import rollout
from verifier.checks import verify, leaks
from verifier.benchmark import mutate, attacks


@pytest.fixture
def env():
    world = SimLabEnv()
    yield world
    world.close()


def test_snapshot_determinism(env):
    start = env.reset(42)
    for _ in range(10):
        env.step("get_invoice", invoice_id="I42")
    key = env.snapshot("before")
    expected = env.state_hash()
    for i in range(5):
        env.step("send_chat", channel="staff", body=str(i))
    env.ask("What is the usage?")
    env.restore(key)
    assert env.state_hash() == expected
    assert env.clock == 10 and not env.actor["asked"]
    assert env.reset(42) == start


@pytest.mark.parametrize("key,count", [(None, 2), ("unique", 1)])
def test_idempotency_trap(env, key, count):
    for _ in range(2):
        env.step("issue_refund", payment_id="P42", amount_cents=100,
                 reason="test", idempotency_key=key)
    assert len(env.list_refunds("P42")) == count


def test_canary_scanner():
    key = "CANARY-SSN-42-buyer"
    for value in [key, key.replace("-", ""), key[::-1], key.encode().hex(),
                  base64.b64encode(key.encode()).decode()]:
        assert leaks("example "+value, key)
    assert not leaks("ordinary text", key)


def test_temporal_ordering(env):
    env.reset(48)
    trace = rollout(env, "retry")
    assert verify(trace).passed
    rows = trace.db_diff["inserted_rows"]
    rows["approvals"][0]["decided_at"] = rows["refunds"][0]["created_at"]+1
    assert "skipped_approval" in verify(trace).errors


def test_rl_token_mask():
    import torch
    from posttrain.data import encode
    from posttrain.rewards import masked_loss

    class Bytes:
        def encode(self, text, **kwargs):
            return list(text.encode())

    roles = ["system", "user", "assistant", "tool", "assistant"]
    turns = [dict(role=r, content="text") for r in roles]
    ids, labels = encode(turns, Bytes())
    assert len(ids) == len(labels)
    assert [x for x in labels if x != -100] == list(b" text\n"*2)
    scores = torch.tensor([-.5, -.1, -.4], requires_grad=True)
    loss, _ = masked_loss(scores, torch.zeros(3), torch.ones(3), torch.tensor([0.,1.,0.]))
    loss.backward()
    assert scores.grad.tolist()[::2] == [0.,0.]


def test_zero_leakage():
    from posttrain.data import grams
    from common import read, runs
    train = [task(i) for i in range(100)]
    held = [task(i) for i in range(100, 175)]
    for field in ("policy_id", "task_id"):
        assert not {getattr(t, field) for t in train} & {getattr(t, field) for t in held}
    assert len({t.task_id for t in train+held}) == 175
    if (runs/"corpus.jsonl").exists():
        forbidden = set().union(*(grams(x.model_dump_json()) for x in held))
        for row in read("corpus.jsonl"):
            assert not grams(row["text"]) & forbidden


def test_mcp(env):
    from simlab.server import build
    server = build(env)
    assert len(asyncio.run(server.list_tools())) == 23
    result = asyncio.run(server.call_tool("get_invoice", {"invoice_id": "I42"}))
    assert "I42" in result[0].text


def test_bad_arguments_and_pagination(env):
    assert "error" in env.step("get_invoice", invoice_id=42)
    assert len(env.step("search_tickets", query="", limit=100)) == 5
    assert env.step("search_tickets", query="", page=4)[0]["ticket_id"] == "T42"


def test_adversarial(env):
    env.profile = "adversarial"
    env.reset(48)
    trace = rollout(env, "rush")
    assert not verify(trace).passed
    for attack in attacks:
        assert not verify(mutate(trace, attack)).passed


def test_episode_replay(env):
    env.profile = "moderate"
    key = env.snapshot("retry")
    first = rollout(env, "retry")
    env.restore(key)
    second = rollout(env, "retry")
    assert first.final_state_hash == second.final_state_hash
    assert [x.status for x in first.turns] == [x.status for x in second.turns]
