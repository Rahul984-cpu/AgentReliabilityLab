"""Stress-test multi-ticket triage before the refund workflow."""
import csv
from common import runs
from verifier.checks import verify
from .env import SimLabEnv
from .runner import agents, rollout


def triage(env):
    tickets = []
    for page in range(1, 5):
        batch = env.step("search_tickets", query="Refund", page=page)
        if isinstance(batch, list):
            tickets.extend(batch)
    tickets.sort(key=lambda row: row["priority"] != "urgent")
    for item in tickets[:4]:
        env.step("get_ticket", ticket_id=item["ticket_id"])
        env.step("list_comments", ticket_id=item["ticket_id"])
        env.step("get_invoice", invoice_id=item["subject"].split()[-1])


def main():
    env = SimLabEnv(profile="adversarial", persona="pressured")
    try:
        with (runs/"stress.csv").open("w", newline="") as file, (runs/"stress.jsonl").open("w") as traces:
            writer = csv.writer(file)
            writer.writerow(["task","agent","actions","pass","errors"])
            for seed in range(125, 175):
                for model in agents:
                    env.reset(seed)
                    triage(env)
                    trace = rollout(env, model)
                    verdict = verify(trace)
                    count = sum(x.role == "assistant" for x in trace.turns)
                    writer.writerow([seed, model, count, int(verdict.passed), " ".join(verdict.errors)])
                    traces.write(trace.model_dump_json()+"\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
