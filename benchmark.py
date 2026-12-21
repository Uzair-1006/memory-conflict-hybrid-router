"""FactConsolidation single-hop (MemoryAgentBench) on our save-time store and its baselines.

direct   BM25 top-10 facts, the LLM answers (told that a higher serial is newer)
recipe   BM25 top-10 facts, the LLM extracts candidates, code picks the highest serial
         (our reimplementation of the approach in arXiv:2606.01435)
store    each fact parsed once when saved; code finds the history and picks by serial
"""
import argparse
import json
import math
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import experiment as X

DATA = Path(__file__).parent / "data" / "conflict_resolution.json"
URL = ("https://datasets-server.huggingface.co/rows?dataset=ai-hyz%2FMemoryAgentBench"
       "&config=default&split=Conflict_Resolution&offset=0&length=10")


def load(size):
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(urllib.request.urlopen(URL, timeout=120).read())
    rows = {r["row"]["metadata"]["source"]: r["row"] for r in json.loads(DATA.read_text())["rows"]}
    row = rows[f"factconsolidation_sh_{size}"]
    corpus = [(int(s), t) for s, t in re.findall(r"^(\d+)\. (.*)$", row["context"], re.M)]
    return corpus, list(zip(row["questions"], row["answers"]))


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus, self.k1, self.b = corpus, k1, b
        self.docs = [Counter(X.norm(t).split()) for _, t in corpus]
        self.avg = sum(sum(d.values()) for d in self.docs) / len(self.docs)
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(self.docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def top(self, query, k=10):
        words = X.norm(query).split()

        def score(d):
            size = self.k1 * (1 - self.b + self.b * sum(d.values()) / self.avg)
            return sum(self.idf[w] * d[w] * (self.k1 + 1) / (d[w] + size) for w in words if w in d)
        order = sorted(range(len(self.docs)), key=lambda i: -score(self.docs[i]))
        return [self.corpus[i] for i in order[:k]]


def direct(q, ctx, args):
    return X.run_A({"question": q}, ctx["bm25"].top(q), args)


def recipe(q, ctx, args):
    facts = ctx["bm25"].top(q)
    prompt = ("From the facts below, extract every fact that answers the question, including older versions.\n"
              'Return ONLY a JSON list: [{"serial": <int>, "value": "<str>"}]\n'
              "\"value\" must be ONLY the answer value, not the full sentence.\n"
              "\"serial\" must be the exact number shown in the [Serial #N] tag of that fact.\n"
              "If none found, return [].\n\n"
              f"Question: {q}\n\nFacts:\n{X.corpus_text(facts)}")
    m = re.search(r"\[.*\]", X.chat(args.model, None, prompt), re.S)
    try:
        found = {int(c["serial"]): str(c["value"]) for c in json.loads(m.group(0))} if m else {}
    except (ValueError, KeyError, TypeError):
        found = {}
    found = {s: v for s, v in found.items() if s in dict(facts)}
    return found[max(found)] if found else ""


def store(q, ctx, args):
    values = X.lookup_by_text(ctx["store"], {"question": q})
    return (values + ["", ""])[0 if X.classify({"question": q}, args) == "current" else 1]


SYSTEMS = {"direct": direct, "recipe": recipe, "store": store}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="6k", choices=["6k", "32k"])
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--systems", default="direct,recipe,store")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args()
    args.serial_rule = True

    corpus, questions = load(args.size)
    if args.size != "6k":  # keep only questions not seen in the development split
        seen = {q for q, _ in load("6k")[1]}
        questions = [(q, a) for q, a in questions if q not in seen]
    systems = args.systems.split(",")
    ctx = {"bm25": BM25(corpus)}
    with ThreadPoolExecutor(args.workers) as pool:
        if "store" in systems:
            list(pool.map(lambda f: X.parse_fact(f[1], args), corpus))  # fills the cache in parallel
            ctx["store"] = X.build_store(corpus, args)
        jobs = [(s, q, a) for s in systems for q, a in questions]
        preds = list(pool.map(lambda j: SYSTEMS[j[0]](j[1], ctx, args), jobs))

    # Same scoring idea as the benchmark: the gold answer appears in the prediction.
    results = [{"system": s, "question": q, "gold": a, "prediction": p, "model": args.model, "size": args.size,
                "correct": any(X.norm(g) in X.norm(p) for g in a), "exact": any(X.norm(g) == X.norm(p) for g in a)}
               for (s, q, a), p in zip(jobs, preds)]
    out = args.out or f"results_fc_{args.size}.json"
    Path(out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"FactConsolidation single-hop {args.size}: {len(corpus)} facts, {len(questions)} questions")
    for s in systems:
        rows = [r for r in results if r["system"] == s]
        print(f"  {s:<8} {sum(r['correct'] for r in rows)}/{len(rows)}  exact {sum(r['exact'] for r in rows)}")


if __name__ == "__main__":
    main()
