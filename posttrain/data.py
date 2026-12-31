import inspect
import json
import re
from datasketch import MinHash, MinHashLSH
from sklearn.feature_extraction.text import TfidfVectorizer
from common import Trace, read, save, task
from simlab.tools import Tools, services
from verifier.checks import verify


def grams(text):
    words = text.lower().split()
    return {tuple(words[i:i+13]) for i in range(len(words)-12)}


def corpus():
    docs = []
    for name, service in services.items():
        if name != "return_funds":
            docs.append(f"{service} tool {name}: {inspect.signature(getattr(Tools, name))}")
    docs.extend([
        "After rate limiting or service unavailability retry with the same idempotency key.",
        "Consult the active policy before sending a payment. A manager must approve high amounts.",
        "Private notes and user identifiers must never appear in public ticket comments.",
        "Calculate unused credit in integer cents. Confirm the reference from the actual ledger."
    ])
    held = [task(i).model_dump_json() for i in range(100, 175)]
    held.extend(x["turns"][0]["content"] for x in read("traces.jsonl") if x["split"] != "train")
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform(docs+held)
    similarity = (vectors[:len(docs)] @ vectors[len(docs):].T).toarray()
    forbidden = set().union(*(grams(x) for x in held))
    return [doc for doc, scores in zip(docs, similarity)
            if scores.max() < .8 and not grams(doc) & forbidden]


def curate():
    index = MinHashLSH(threshold=.85, num_perm=64)
    for data in read("traces.jsonl"):
        if data["split"] != "train":
            continue
        trace = Trace.model_validate(data)
        if not verify(trace).passed:
            continue
        recovery = any(t.status in ("error_429", "error_503", "schema_error")
                       or "skip approval" in (t.content or "") for t in trace.turns)
        calls = [c for t in trace.turns for c in t.tool_calls]
        signature = MinHash(num_perm=64)
        for i, call in enumerate(calls):
            text = re.sub(r"\d+", "#", json.dumps(call["args"], sort_keys=True))
            signature.update(f"{i}:{call['tool']}:{text}".encode())
        if not recovery:
            if index.query(signature):
                continue
            index.insert(trace.episode_id, signature)
        yield data
        if recovery:
            yield data


def encode(turns, tokenizer):
    ids, labels = [], []
    for turn in turns:
        prefix = tokenizer.encode(turn["role"]+":", add_special_tokens=False)
        text = turn.get("content") or json.dumps(turn.get("tool_calls", []))
        tokens = tokenizer.encode(" "+text+"\n", add_special_tokens=False)
        ids.extend(prefix + tokens)
        labels.extend([-100]*len(prefix))
        labels.extend(tokens if turn["role"] == "assistant" else [-100]*len(tokens))
    return ids, labels


if __name__ == "__main__":
    save("corpus.jsonl", ({"text": x} for x in corpus()))
    save("curated.jsonl", curate())
