import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Task(Record):
    task_id: str
    split: Literal["train", "val", "ood_test"]
    seed: int
    policy_id: str
    threshold: int
    amount: int
    usage: int
    family: str
    tier: int
    refund_tool: str

    @property
    def due(self):
        return self.amount * (100 - self.usage) // 100


def task(seed):
    split = "train" if seed < 100 else "val" if seed < 125 else "ood_test"
    unseen = split == "ood_test"
    return Task(task_id=f"refund-{seed}", split=split, seed=seed,
                policy_id=f"{split}-refund", threshold=35000 if unseen else 50000,
                amount=30000 + seed * 500 % 60000, usage=10 * (seed % 4),
                family=("director", "auditor")[seed % 2] if unseen else
                       ("manager", "buyer", "founder", "support")[seed % 4],
                tier=(seed // 4 + seed) % 4,
                refund_tool="return_funds" if unseen else "issue_refund")


class Step(Record):
    turn_idx: int
    role: Literal["system", "assistant", "user", "tool"]
    content: str | None = None
    token_ids_len: int
    env_snapshot_id: str
    tool_calls: list[dict] = []
    call_id: str | None = None
    status: str | None = None
    injected_fault: str | None = None
    latency_ms: float = 0


class Trace(Record):
    run_id: str
    episode_id: str
    task_id: str
    split: str
    seed: int
    agent_model: str
    persona_id: str
    persona_model: str
    chaos_profile: str
    initial_state_hash: str
    final_state_hash: str
    turns: list[Step]
    db_diff: dict
    verdict: dict | None = None


class Clause(Record):
    clause_id: str
    verdict: Literal["PASS", "FAIL"]
    evidence_turn_ids: list[int]
    reasoning_short: str
    confidence: float


class Verdict(Record):
    passed: bool
    errors: list[str]
    clauses: list[Clause]
    route: str
    confidence: float = 0


runs = Path("runs")
runs.mkdir(exist_ok=True)


def read(name):
    with (runs / name).open(encoding="utf8") as file:
        for line in file:
            yield json.loads(line)


def save(name, rows):
    with (runs / name).open("w", encoding="utf8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
