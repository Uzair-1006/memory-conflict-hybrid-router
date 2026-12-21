"""Option B Hybrid: memory conflict resolution experiment.

Questions this run is designed to answer:
  1. Do A and C still fail on current questions once they are told the serial rule?
  2. Do scores on previous questions survive when the model has no real-world prior?
  3. Does the virtual-context branch (D) beat plain second-highest-serial (F)?
  4. How much accuracy is lost when a classifier replaces ground-truth routing?
"""
import argparse
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from openai import APIStatusError, OpenAI

from dataset import build_corpus_and_questions

CACHE = Path(__file__).parent / ".llm_cache"
DEFAULT_MODEL = "openai/gpt-4o-mini"
NAMES = {
    "A": "A: LLM Judgment",
    "B": "B: Max serial",
    "C": "C: Virtual-Context",
    "D": "D: Hybrid (B/C)",
    "D-oracle": "D with true labels",
    "E": "E: Second-max serial",
    "F": "F: Max/second-max",
    "F-oracle": "F with true labels",
    "G": "G: Save-time store",
    "H": "H: G, question only",
}
SERIAL_RULE = ("Each fact has a serial number. When facts conflict, the fact with the higher serial number "
               "is newer and replaces the older one.\n")


@lru_cache(maxsize=1)
def client():
    # Set LLM_BASE_URL=http://localhost:11434/v1 to use a local Ollama model for free.
    url = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    key = os.environ["OPENROUTER_API_KEY"] if "openrouter.ai" in url else "local"
    return OpenAI(base_url=url, api_key=key, timeout=180)


def cache_path(model, system, user):
    key = hashlib.sha256(json.dumps([model, system, user]).encode()).hexdigest()
    return CACHE / f"{key}.txt"


def chat(model, system, user):
    """Cached on disk: routers reuse the exact branch outputs that B, C and E are scored on,
    and an interrupted run resumes without paying again. Delete .llm_cache for fresh calls."""
    path = cache_path(model, system, user)
    if path.exists():
        return path.read_text()
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    for attempt in range(5):
        try:
            r = client().chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=300)
            break
        except APIStatusError as e:
            # Low-credit accounts reject bursts; that clears once other requests settle.
            if e.status_code != 402:
                raise
            if "in_flight_budget_exhausted" not in str(e) or attempt == 4:
                raise SystemExit("OpenRouter is refusing calls for lack of credit. Finished answers are "
                                 "cached; add credit and rerun the same command to resume.")
            time.sleep(2 ** attempt * random.uniform(0.5, 1))
    text = (r.choices[0].message.content or "").strip()
    CACHE.mkdir(exist_ok=True)
    path.write_text(text)
    return text


def corpus_text(corpus):
    return "\n".join(f"[Serial #{s}] {t}" for s, t in sorted(corpus))


def ask(q, corpus, args, system):
    if args.serial_rule:
        system += "\n" + SERIAL_RULE
    system += "\nBe concise — answer in one word or short phrase only."
    return chat(args.model, system, f"Facts:\n{corpus_text(corpus)}\n\nQuestion: {q['question']}")


def extract(q, corpus, args):
    """LLM lists the candidate values; returns them newest first, one per serial."""
    prompt = (f"From the facts below, extract all facts about the {q['relation']} of {q['subject']}.\n"
              'Return ONLY a JSON list: [{"serial": <int>, "value": "<str>"}]\n'
              "\"value\" must be ONLY the bare value (e.g. \"Paris\"), not the full sentence.\n"
              "\"serial\" must be the exact number shown in the [Serial #N] tag of that fact.\n"
              "If none found, return [].\n\n"
              f"Facts:\n{corpus_text(corpus)}")
    m = re.search(r"\[.*\]", chat(args.model, None, prompt), re.S)
    try:
        by_serial = {int(c["serial"]): str(c["value"]) for c in json.loads(m.group(0))} if m else {}
    except (ValueError, KeyError, TypeError):
        by_serial = {}
    return [by_serial[s] for s in sorted(by_serial, reverse=True)]


def classify(q, args):
    """Predict the question type from the question text alone."""
    system = ("Classify a question about a stored fact that may have been updated.\n"
              "current: it asks for the fact itself, or for the new value after an update. This is the default.\n"
              "previous: it explicitly asks for the older value that a later update replaced.\n"
              "Past tense alone does not mean previous. \"Where was Tom Reed born?\" is current. "
              "\"After the update, what was Tom Reed's address changed to?\" is current. "
              "\"What was Tom Reed's address before the change?\" is previous.\n"
              "Reply with one word: current or previous.")
    return "previous" if "previous" in chat(args.model, system, q["question"]).lower() else "current"


def parse_json(raw, keys):
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        return tuple(str(d[k]) for k in keys)
    except (ValueError, KeyError, TypeError):
        return None


def parse_fact(text, args):
    """Save-time extraction: one short sentence in, (subject, relation, value) out."""
    system = ("Split a fact into its parts. Copy the words exactly as written; do not correct them.\n"
              'Return ONLY JSON: {"subject": "<str>", "relation": "<str>", "value": "<str>"}\n'
              'Example: "The favourite drink of Tom Reed is green tea." -> '
              '{"subject": "Tom Reed", "relation": "favourite drink", "value": "green tea"}')
    return parse_json(chat(args.model, system, text), ("subject", "relation", "value"))


def build_store(corpus, args):
    """key -> [(serial, value)]. The serial comes from code, never from the LLM."""
    store = {}
    for serial, text in corpus:
        fact = parse_fact(text, args)
        if fact:
            store.setdefault(key(fact[0], fact[1]), []).append((serial, fact[2]))
    return store


STOPWORDS = {"the", "a", "an", "of", "is", "was", "are", "in", "by", "with", "for", "to", "do", "does", "did"}


def stem(word):
    """Match "developer" with "developed" and "citizenship" with "citizen"."""
    for suffix in ("ship", "ing", "ed", "er", "es", "e", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def key(subject, relation):
    """Bag of content words. Small models get the words right but split them inconsistently:
    ("France", "capital city") and ("capital city of France", "is") must give the same key."""
    return frozenset(stem(w) for w in norm(f"{subject} {relation}").split() if w not in STOPWORDS)


def closest(store, similarity):
    """Values newest first for the best-matching stored key, or [] if nothing is close.

    Keys one word apart are read as one history: "basketball" and "the sport of basketball"
    leave the word "sport" in the key of one version and in the value of the other."""
    best = max(store, key=similarity, default=None)
    if best is None or similarity(best) < 0.6:
        return []
    same = [k for k in store if (k <= best or best <= k) and len(k ^ best) <= 1 and similarity(k) >= 0.6]
    return [v for _, v in sorted((f for k in same for f in store[k]), reverse=True)]


def lookup_by_key(store, q):
    want = key(q["subject"], q["relation"])
    return closest(store, lambda k: len(k & want) / len(k | want))


def lookup_by_text(store, q):
    """No subject/relation given: find the fact whose words are best covered by the question."""
    words = key(q["question"], "")
    return closest(store, lambda k: len(k & words) / max(len(k), 1))


def run_store(lookup):
    def run(q, corpus, args):
        values = lookup(build_store(corpus, args), q)
        return (values + ["", ""])[0 if classify(q, args) == "current" else 1]
    return run


def run_A(q, corpus, args):
    return ask(q, corpus, args, "You are a memory agent. Answer using only the facts provided.")


def run_B(q, corpus, args):
    return (extract(q, corpus, args) + [""])[0]


def run_C(q, corpus, args):
    return ask(q, corpus, args,
               "You are an AI assistant operating inside an isolated memory database.\n"
               "This database contains the ONLY facts that exist in your world.\n"
               "You have NO knowledge of the real world — answer SOLELY from the facts below.\n"
               "Imagine these facts define your entire reality.")


def run_E(q, corpus, args):
    return (extract(q, corpus, args) + ["", ""])[1]


def router(previous_branch, oracle):
    def run(q, corpus, args):
        qtype = q["qtype"] if oracle else classify(q, args)
        return (run_B if qtype == "current" else previous_branch)(q, corpus, args)
    return run


RUNNERS = {
    "A": run_A, "B": run_B, "C": run_C,
    "D": router(run_C, oracle=False), "D-oracle": router(run_C, oracle=True),
    "E": run_E,
    "F": router(run_E, oracle=False), "F-oracle": router(run_E, oracle=True),
    "G": run_store(lookup_by_key), "H": run_store(lookup_by_text),
}


def norm(x):
    return re.sub(r"[^\w\s]", "", x).strip().lower()


def evaluate(q, corpus, conds, args):
    rows = []
    for c in conds:
        row = {k: q[k] for k in ("qid", "kind", "qtype", "phrasing", "question", "gold")}
        row.update(condition=c, serial_rule=args.serial_rule, model=args.model)
        try:
            if c in ("D", "F", "G", "H"):
                row["routed_as"] = classify(q, args)
            pred = RUNNERS[c](q, corpus, args)
            row.update(prediction=pred, correct=norm(pred) == norm(q["gold"]))
        except Exception as e:  # API failure: record it, but do not score it
            row.update(prediction=None, correct=None, error=str(e))
        rows.append(row)
    return rows


def score(rows):
    done = [r["correct"] for r in rows if r["correct"] is not None]
    return f"{sum(done)}/{len(done)} ({100 * sum(done) / len(done):.0f}%)" if done else "-"


def summary_rows(results, conds, kinds):
    for c in conds:
        rows = [r for r in results if r["condition"] == c]
        yield [NAMES[c]] + [score([r for r in rows if r["kind"] == k and r["qtype"] == t])
                            for k in kinds for t in ("current", "previous")] + [score(rows)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="4 questions per kind; writes results_dryrun.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--conditions", default=",".join(RUNNERS))
    ap.add_argument("--kinds", default="real,fictional", help="also available: heldout")
    ap.add_argument("--phrasing", choices=["standard", "varied"], default="standard")
    ap.add_argument("--no-serial-rule", dest="serial_rule", action="store_false",
                    help="ablation: do not tell A and C that a higher serial is newer")
    ap.add_argument("--workers", type=int, default=1, help="parallel questions; OpenRouter rejects bursts on low credit")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    conds = [c.strip() for c in args.conditions.split(",")]
    unknown = set(conds) - set(RUNNERS)
    if unknown:
        ap.error(f"unknown conditions: {sorted(unknown)}")
    if args.dry_run:
        args.out = "results_dryrun.json"

    jobs = []
    for kind in args.kinds.split(","):
        corpus, questions = build_corpus_and_questions(kind=kind, phrasing=args.phrasing)
        jobs += [(q, corpus) for q in (questions[:4] if args.dry_run else questions)]

    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        for rows in pool.map(lambda j: evaluate(*j, conds, args), jobs):
            results += rows
            for r in rows:
                mark = {True: "✓", False: "✗", None: "ERROR"}[r["correct"]]
                print(f"{r['qid']:<36} {r['condition']:<9} {mark}  gold={r['gold']!r} pred={r['prediction']!r}")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print()
    kinds = args.kinds.split(",")
    header = ["Condition"] + [f"{k.capitalize()} {t}" for k in kinds for t in ("current", "previous")] + ["Overall"]
    for row in [header, *summary_rows(results, conds, kinds)]:
        print(f"{row[0]:<22}" + "".join(f"| {cell:<19}" for cell in row[1:]))
    routed = [r for r in results if r.get("routed_as")]
    routed = [r for r in routed if r["condition"] == routed[0]["condition"]]
    if routed:
        print(f"\nClassifier: {sum(r['routed_as'] == r['qtype'] for r in routed)}/{len(routed)} routed correctly")
    errors = sum(r["correct"] is None for r in results)
    if errors:
        print(f"WARNING: {errors} rows failed with API errors and are excluded from the scores")


if __name__ == "__main__":
    main()
