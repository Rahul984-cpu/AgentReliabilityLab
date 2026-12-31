import argparse
import inspect
from functools import wraps
from threading import Lock
from mcp.server.fastmcp import FastMCP
from .env import SimLabEnv, services


def build(env, service="all"):
    server = FastMCP(service)
    lock = Lock()

    def register(name):
        method = getattr(env, name)

        @wraps(method)
        def call(**args):
            with lock:
                return env.step(name, **args)

        call.__signature__ = inspect.signature(method)
        server.add_tool(call, name=name)

    for name, group in services.items():
        if service not in ("all", group):
            continue
        if name in ("issue_refund", "return_funds") and name != env.task.refund_tool:
            continue
        register(name)
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--service", choices=["all", *set(services.values())], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(SimLabEnv(args.seed), args.service).run()
