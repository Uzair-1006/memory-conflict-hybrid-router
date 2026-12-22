# Extract Once, Decide in Code: Save-Time Fact Extraction for Reliable Agent Memory with Small Local LLMs

An experiment extending the paper **"Don't Ask the LLM to Track Freshness"** (MemoryAgentBench FactConsolidation benchmark; [arXiv:2606.01435](https://arxiv.org/abs/2606.01435), since retitled "Reliable Post-Retrieval Assembly for Agent Memory"). It tests a two-branch hybrid that handles both *current-value* and *previous-value* questions over a memory containing conflicting facts.

## The Problem

LLM agents with long-term memory often hold conflicting facts: an old value and a newer update.

- **Current-value questions** ("What *is* the capital of France?"): the paper showed that Python's `max(serial)`, not the LLM, should pick the newest fact. This reaches 78–95% accuracy.
- **Previous/relative questions** ("What *was* it before the latest update?"): `max()` is the wrong operator here, and the paper admits failure on this case.
- **Prior override:** LLMs also answer from real-world knowledge ("Paris") even when memory says otherwise ("Lyon").

## The Approach

The project first tested a two-branch hybrid router (condition D below). On a small local model it failed, and the cause was extraction: asked to find every version of a fact among hundreds, the model often returned one or none. The final method moves extraction to save time:

1. When a fact is stored, the LLM splits that one sentence into subject, relation and value.
2. Code attaches the serial number and keeps the history of every value.
3. At question time, code finds the history whose words best match the question, and the LLM only labels the question as current or previous.
4. Code returns the newest or the second-newest value.

The model never sees the whole memory and never chooses between versions, so its prior knowledge cannot override a stored fact.

## Conditions Tested

| ID | Condition | Description |
|---|---|---|
| A | LLM Judgment | Baseline: the LLM reads all facts and answers |
| B | Max serial | LLM extracts candidates, Python picks the highest serial |
| C | Virtual-Context | Isolation framing prompt, LLM answers directly |
| D | Hybrid Router | B for current questions, C for previous questions |
| E | Second-max serial | Same extraction as B, Python picks the second-highest serial |
| F | Deterministic Router | B for current questions, E for previous questions |
| G | Save-time store | Each fact is parsed once when saved; Python looks up the history and picks by serial |
| H | G, question only | As G, but finds the fact from the question text instead of being given its subject and relation |

G and H never show the LLM the whole memory. It reads one sentence at a time, and the serial number is attached by code.

A and C are told that a higher serial is newer (`--no-serial-rule` removes this). D and F route with an LLM classifier that sees only the question; `D-oracle` and `F-oracle` route with the true label, as an upper bound.

## Dataset

- 16 `real` pairs: a strong real-world fact (Paris) plus a newer counterfactual (Lyon)
- 16 `fictional` pairs about invented subjects, so the model has no prior to answer from
- 16 `heldout` pairs, written after the save-time lookup was fixed, to check it on unseen facts (`--kinds heldout`)
- Each kind has its own 224-fact memory and 32 questions (current and previous for each pair)
- `--phrasing varied` rewords the questions to test the classifier

## Results: qwen2.5:7b, run locally

### FactConsolidation (MemoryAgentBench), single-hop

`python benchmark.py --size 6k` (development) and `--size 32k` (90 held-out questions).

| System | 6K dev (n=100) | 32K held-out (n=90) |
|---|---|---|
| Direct answering, BM25 top-10 | 42 | 55 (61%) |
| Extract-then-execute, BM25 top-10 | 76 | 75 (83%) |
| **Save-time store** | **97** | **86 (96%)** |

The lookup and the classifier were corrected on the 6K split, then frozen before the 32K run.

### Controlled set, current and previous questions

| Condition | Standard wording | Varied wording | Held-out, standard | Held-out, varied |
|---|---|---|---|---|
| A: LLM Judgment | 36/64 | 37/64 | 18/32 | 18/32 |
| F: Deterministic Router | 17/64 | 17/64 | – | – |
| **H: Save-time store** | **62/64** | **59/64** | **32/32** | **31/32** |

F fails because question-time extraction fails: Qwen found both versions correctly for only 7 of 32 facts among 224. Full statistics and limitations are in [paper_section.md](paper_section.md).

## Results: original version, gpt-4o-mini

> These numbers, `results.json` and `RESULTS.md` come from the original version: real items only (including the speed of light medal, since moved to the fictional set), no serial rule for A and C, and true-label routing. The updated experiment has not been fully run on this model.

Model: `openai/gpt-4o-mini` via OpenRouter, `temperature=0`. Full per-question detail is in [RESULTS.md](RESULTS.md).

| Condition | Current (n=16) | Previous (n=16) | Overall (n=32) |
|---|---|---|---|
| A: LLM Judgment | 0/16 (0%) | 15/16 (93%) | 15/32 (46%) |
| B: Deterministic | 15/16 (93%) | 1/16 (6%) | 16/32 (50%) |
| C: Virtual-Context | 0/16 (0%) | 15/16 (93%) | 15/32 (46%) |
| D: Hybrid Router | 15/16 (93%) | 15/16 (93%) | **30/32 (93%)** |

**Findings**

- A scores 0% on current questions because it answers from real-world priors.
- B is strong on current questions and near 0% on previous ones, as predicted.
- D is the only condition that does well on both types.
- C did **not** beat A, so the hypothesis that framing suppresses prior override is not supported on this model.

## Limitations

- One model (qwen2.5:7b) so far. A claim about small models in general needs at least two or three.
- The 6K split and the controlled development facts were used to correct the method. The 32K held-out questions and the held-out pairs are the fair estimates.
- FactConsolidation asks only for current values, and the classifier defaults to current, which favours it there.
- Controlled facts have at most two versions and follow one sentence template. Benchmark sentences follow a limited set of templates.
- The extract-then-execute baseline is our reimplementation with a simple BM25 retriever, not the original authors' code.
- The store needs one LLM call per stored fact.
- Two of the four held-out benchmark errors appear to be label errors (the gold answer is the older fact). They are still counted as wrong.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with your OpenRouter key:

```
OPENROUTER_API_KEY=your_key
```

## Usage

```bash
# Verify the dataset
python dataset.py

# Load the key, then do a cheap dry run (4 questions per kind)
set -a; source .env; set +a
python experiment.py --dry-run

# Full run (writes results.json)
python experiment.py
```

| Flag | Description |
|---|---|
| `--dry-run` | Run 4 questions per kind; writes `results_dryrun.json` |
| `--model MODEL` | Override the default model string |
| `--conditions A,B,C` | Run a subset of conditions |
| `--kinds real,fictional,heldout` | Choose the fact sets |
| `--phrasing varied` | Use reworded questions |
| `--no-serial-rule` | Ablation: do not tell A and C the serial rule |
| `--workers N` | Questions run in parallel (default 1) |
| `--out FILE` | Output file (default `results.json`) |

Answers are cached in `.llm_cache/`, so an interrupted run resumes. Delete it to force fresh calls.

### Run locally for free

```bash
OLLAMA_CONTEXT_LENGTH=8192 ollama serve    # a smaller limit can cut off the facts
export LLM_BASE_URL=http://localhost:11434/v1
python experiment.py --model qwen2.5:7b --out results_qwen_standard.json
```

## Project Structure

```
optionb/
├── dataset.py            # controlled fact sets and questions
├── experiment.py         # conditions A–H, save-time store, classifier, evaluation
├── benchmark.py          # FactConsolidation runner (downloads data/ on first use)
├── results_qwen_*.json   # controlled-set results, qwen2.5:7b
├── results_fc_*.json     # FactConsolidation results, qwen2.5:7b
├── results.json, RESULTS.md  # original gpt-4o-mini run
├── paper_section.md      # results write-up
├── paper_values.md       # values formatted for the conference paper
├── SKILL.md              # original build spec
└── README.md
```

## Hypotheses (original version)

1. B > A on current questions: supported
2. B ≈ 0% on previous questions: supported
3. C > A on prior-heavy items: **not supported**
4. C < B on current questions: supported
5. D ≈ best on both types: supported only with true labels and gpt-4o-mini; **not supported** on qwen2.5:7b, where the save-time store (G/H) is best
