# SimLab

Use `python -m simlab.runner` to build 175 tasks and run five scripted strategies against three personas. The task split is 100 training, 25 validation and 50 held out. Every task concerns a refund. Test cases change the threshold, persona family and refund tool. The SQLite world is temporary and contains no real accounts.

Run `python -m simlab.server` for a single stdio MCP process with all five services sharing a database. A client can also request a restricted server with `--service billing`, `crm`, `wiki`, `rbac` or `comms`. Separate processes have separate worlds. Set `--seed 125` for the renamed refund tool.

```python
from simlab.env import SimLabEnv

env = SimLabEnv(42, profile="moderate")
try:
    key = env.snapshot("before")
    print(env.step("get_invoice", invoice_id="I42"))
    env.restore(key)
finally:
    env.close()
```

Snapshots use SQLite backup plus in-memory copies of the actor, random state, clock and transcript. The trace's s-prefixed turn markers are logical clock positions. Only explicit snapshot keys can be restored in the live environment. The generic trace length field counts UTF-8 bytes. Training uses the model tokenizer separately.

Use `python -m simlab.long_horizon` for a separate adversarial triage test. Use `python -m simlab.agents --model MODEL --stop 1` for a local OpenAI-compatible endpoint on port 8000. This optional collector sends simulated tool schemas and messages to the configured endpoint and saves its own JSONL. It does not replace the scripted benchmark.
