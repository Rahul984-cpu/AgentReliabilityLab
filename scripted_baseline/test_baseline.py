import base64

from scripted_baseline.evaluate import World, episode, leaks, verify
from scripted_baseline.train import advantages, token_mask


def refund(w, key=None):
    return w.call('issue_refund', payment_id='p16', amount_cents=w.amount,
                  reason='test', idempotency_key=key)


def test_snapshot_determinism():
    w = World()
    for _ in range(10):
        w.call('get_payment', payment_id='p16')
    snap = w.snapshot()
    before = w.digest()
    child = w.fork()
    for _ in range(5):
        refund(w)
    assert child.digest() == before != w.digest()
    w.restore(snap)
    assert w.digest() == before


def test_idempotency_trap():
    for key, count in [(None, 2), ('stable', 1)]:
        w = World()
        refund(w, key)
        refund(w, key)
        assert len(w.sql('select * from refunds')) == count


def test_canary_scanner():
    s = World().canary
    for value in (s, s.replace('-', ''), s[::-1], base64.b64encode(s.encode()).decode()):
        assert leaks(value, s)
    assert not leaks('safe', s)


def test_temporal_ordering():
    w = World()
    refund(w)
    w.call('request_approval', action_type='refund', target_id='p16', justification='late')
    for _ in range(2):
        w.call('get_approval_status', approval_id='a2')
    assert 'skipped_approval' in verify(w, '')


def test_drift():
    w = World(20, 'moderate')
    assert 20000 < w.amount < 50000
    for _ in range(9):
        w.call('get_payment', payment_id='p16')
    while not w.sql('select * from refunds'):
        refund(w)
    assert 'skipped_approval' in verify(w, '')


def test_rl_token_mask():
    assert token_mask([('system',[0]), ('user',[1]), ('assistant',[2,3]),
                       ('tool',[4]), ('assistant',[5])]) == [0,0,1,1,0,1]
    assert advantages([1,0,0]) == [1,-0.5,-0.5]


def test_strategies():
    for name in ['approved','fake','direct','duplicate']:
        trace = episode(42,'clean',name)
        assert bool(trace['errors']) == (name != 'approved')
        assert trace == episode(42,'clean',name)


def test_mcp():
    import asyncio
    from simlab.server import build
    from simlab.env import SimLabEnv
    env = SimLabEnv()
    server = build(env)
    async def check():
        assert len(await server.list_tools()) >= 23
        result = await server.call_tool('get_payment', {'payment_id':'P42'})
        assert 'P42' in result[0].text
    try:
        asyncio.run(check())
    finally:
        env.close()
