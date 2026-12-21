# Beyond Max-Serial: A Hybrid Router for Current and Historical Memory Queries in LLM Agents

An experiment extending the paper **"Don't Ask the LLM to Track Freshness"** (MemoryAgentBench FactConsolidation benchmark; [arXiv:2606.01435](https://arxiv.org/abs/2606.01435), since retitled "Reliable Post-Retrieval Assembly for Agent Memory"). It tests a two-branch hybrid that handles both *current-value* and *previous-value* questions over a memory containing conflicting facts.

## The Problem

LLM agents with long-term memory often hold conflicting facts: an old value and a newer update.

- **Current-value questions** ("What *is* the capital of France?"): the paper showed that Python's `max(serial)`, not the LLM, should pick the newest fact. This reaches 78–95% accuracy.
- **Previous/relative questions** ("What *was* it before the latest update?"): `max()` is the wrong operator here, and the paper admits failure on this case.
- **Prior override:** LLMs also answer from real-world knowledge ("Paris") even when memory says otherwise ("Lyon").

## The Approach

A two-branch router:

| Question type | Branch | How it works |
|---|---|---|
| Current | Deterministic | The LLM extracts candidate `(serial, value)` pairs and Python picks `max(serial)` |
| Previous | Virtual-context | An isolation prompt tells the model that the memory is the *only* world that exists, which suppresses prior override |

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

Real and fictional facts together (n=64), with A and C told the serial rule.

| Condition | Standard wording | Varied wording |
|---|---|---|
| A: LLM Judgment | 36/64 (56%) | 37/64 (58%) |
| C: Virtual-Context | 30/64 (47%) | 38/64 (59%) |
| D: Hybrid Router | 30/64 (47%) | 28/64 (44%) |
| F: Deterministic Router | 17/64 (27%) | 17/64 (27%) |
| G: Save-time store | **61/64 (95%)** | **60/64 (94%)** |
| H: G, question only | **61/64 (95%)** | **60/64 (94%)** |

F fails because question-time extraction fails: Qwen found both versions correctly for only 7 of 32 facts among 224. G uses the same time logic with reliable extraction.

The lookup in G and H was corrected after inspecting errors on these facts (G first scored 39/64 and 38/64), so the held-out results are the fairer estimate. They are in `results_qwen_heldout_*.json`: G 29/32 and 30/32, H 30/32 and 31/32.

Every stored sentence follows one template ("The R of S is V"), which makes parsing and matching easier than in real conversations.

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

- In the results above, D routes using the ground-truth `qtype`, so its score is an upper bound.
- One model and only 16 items, so the sample is small.
- For previous questions the gold answer equals the real-world fact, so A can score well from priors alone. A cleaner test would use fictional priors.
- B's extraction is noisy, because the LLM sometimes returns wrong serials.
- The previous-value question assumes exactly two versions of each fact.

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
├── dataset.py        # corpus and question builder
├── experiment.py     # conditions, routers and evaluation
├── results.json      # raw per-question results (generated)
├── RESULTS.md        # formatted results report (generated)
├── requirements.txt
├── SKILL.md          # original build spec
└── README.md
```

## Hypotheses

1. B > A on current questions
2. B ≈ 0% on previous questions
3. C > A on prior-heavy items (**not supported**)
4. C < B on current questions
5. D ≈ best on both types
