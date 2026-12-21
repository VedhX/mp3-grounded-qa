# MP3 · Grounded Q&A — A Cited Document Assistant

The MP2 Mini-RAG pipeline over five Sherlock Holmes story summaries, made trustworthy: it **cites**
its sources inline, **abstains** ("I don't know based on the provided documents.") when nothing
retrieved is relevant enough, and ships a small **evaluation** harness that measures how well it
does. Built directly on the `openai` and `qdrant-client` libraries, with no LangChain or LlamaIndex.

Week 12 deliverable (Mini Project 3) for IITM Pravartak's Advanced Certificate in Agentic AI and
RAG Engineering. Stack: `text-embedding-3-small`, `gpt-4o-mini`, Qdrant. It demonstrates two of the
eight production KPIs: grounded response rate and hallucination rate.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then put your OPENAI_API_KEY in it
make qdrant                       # a local Qdrant in Docker (skips if one is already on :6333)

python mp3_grounded_qa.py selftest   # OFFLINE: checks the four functions, needs no key and no Qdrant
python mp3_grounded_qa.py ingest     # build the collection (once)
python mp3_grounded_qa.py ask        # cited answers, and an "I don't know"
python mp3_grounded_qa.py eval       # the evaluation table
```

`make selftest`, `make ingest`, `make ask`, `make eval` (saves `mp3_eval.txt`), `make sweep` and
`make test` do the same. If your OpenAI key goes through a proxy, also set `OPENAI_BASE_URL` in
`.env`. With `QDRANT_URL` empty the script falls back to an embedded on-disk Qdrant in
`data/db/qdrant_storage`, so it runs with no server at all.

## What it adds to MP2

Try `What killed Julia Stoner?` (answerable) and `Who is Professor Moriarty?` (not in the corpus).

| Capability | Function | Lives in |
|---|---|---|
| **Citations**: number the retrieved chunks `[1..n]` for the prompt and keep a parallel source map | `format_context` | `src/rag/generator.py` |
| **Citations**: parse the `[n]` markers in an answer, flag any that do not map to a real source | `validate_citations` | `src/rag/generator.py` |
| **Abstention**: refuse when nothing was retrieved or the best score is below the threshold | `should_abstain` | `src/rag/retriever.py` |
| **Evaluation**: score the assistant over a question set into the four rates | `evaluate` | `src/eval/golden.py` |

`mp3_grounded_qa.py` is the command-line entry point and re-exports all four.

```
question → embed → top-k chunks → best score below the threshold? ──yes──→ "I don't know…"  (score_gate)
                                          │ no
                                          ▼
              numbered excerpts → gpt-4o-mini (cite as [n], or say you don't know)
                                          │
                       model abstained in prose? ──yes──→ "I don't know…"  (model)
                                          │ no
                                          ▼
                   validate the [n] markers → answer + citations + any fabricated markers
```

Abstention has two layers: the score gate is the main defence, and the prompt is the backup. A
reply that contains the abstain phrase counts as an abstention (with reason `model`), whatever else
it says. Every result carries `abstain_reason` so the two can be told apart.

## The evaluation table

`python mp3_grounded_qa.py eval` runs `data/predefined_questions.jsonl` (4 answerable, 2 that must
abstain) plus my 3 questions in `data/learner_questions.jsonl`, and prints one row per question
and four rates:

| Rate | Meaning |
|---|---|
| Retrieval hit rate | answerable questions whose expected story is among the retrieved chunks |
| Grounded & cited rate | answerable questions answered, citing the expected story, with no fabricated marker (KPI) |
| Abstention accuracy | must-abstain questions that were refused |
| Hallucination rate | must-abstain questions that were answered anyway; lower is better (KPI) |

"Grounded" means cited and valid. It does not check that the cited excerpt really supports every
claim; that needs reading the answers, which `eval` also writes out in full to `mp3_answers.md`.
With 6 answerable and 3 must-abstain questions each rate moves in steps of 0.167 or 0.333, so treat
them as coarse. The settings used are printed on the first line of the table.

## Tuning the abstention threshold

The score gate abstains when the best chunk's cosine score is below `RETRIEVAL_THRESHOLD`
(default 0.30, set in `.env`). Pick it from measured scores rather than guessing:

```bash
python mp3_grounded_qa.py sweep              # or: sweep 0.25 0.35 0.45
```

It lists the best retrieved score for every question, says whether any threshold separates the
must-abstain questions from the answerable ones, and tabulates the four rates (plus how many
answerable questions ended up refused, by the gate or by the model) for each threshold. Each question is retrieved once and
sent to the model at most once, however many thresholds are tried. Set the chosen value in `.env`
and re-run `eval`.

If answerable questions are refused even though their best score is high, the threshold is not the
problem: the chunk that holds the answer was not among the ones retrieved. `mp3_answers.md` lists the
retrieved sections for every question, refusals included, so this is easy to see. Retrieving more
chunks (`RETRIEVAL_TOP_K=5` in `.env`) can fix it; it does not change what the score gate refuses.

## Results

Two runs are kept, and the first line of each table states its settings. `mp3_eval_k3.txt` uses the
code defaults (3 chunks, threshold 0.30); `mp3_eval.txt` uses the values in `.env.example` (5 chunks,
threshold 0.48).

| | 3 chunks, 0.30 | 5 chunks, 0.48 |
|---|---|---|
| Retrieval hit rate | 0.833 | 1.0 |
| Grounded & cited rate | 0.333 | 0.667 |
| Abstention accuracy | 1.0 | 1.0 |
| Hallucination rate | 0.0 | 0.0 |

Retrieving 5 chunks instead of 3 is what lifted the grounded rate: the chunk that holds the answer
was often ranked 4th or 5th. The threshold changed only which layer refuses the must-abstain
questions (at 0.48 the score gate stops all three; at 0.30 the model did for two of them). The
questions that are still refused are listed, with the sections retrieved for each, in
`mp3_answers.md`.

## Questions

- `data/predefined_questions.jsonl`: the 6 questions supplied with the brief.
- `data/learner_questions.jsonl`: 3 more. Two are answerable and on different stories (one about
  who stole the Blue Carbuncle, one multi-hop across two sections of The Engineer's Thumb), and one
  must abstain (Mycroft Holmes, who is not in these five stories).

## Project layout

This project follows the standard RAG layout. MP3 uses the parts marked with `*`; the rest are
placeholders from the shared scaffold.

```
mp3_grounded_qa.py            * CLI: selftest / ingest / ask / eval / sweep
config/                       * settings.py (credentials, threshold, constants), logging_config.py
src/rag/                      * document_loader, chunking, embeddings, vector_store, retriever,
                                generator, prompts/
src/eval/golden.py            * question loading and the evaluation harness
src/eval/threshold_sweep.py   * the threshold sweep
src/schemas/rag.py            * typed shapes for chunks, sources, answers and eval rows
data/raw_markdown/            * the five story summaries
data/*_questions.jsonl        * predefined and learner questions
data/db/                      * embedded Qdrant store (git-ignored)
docs/adr/                     * design decision record
tests/                        * offline tests
api/, ui/, bin/, scripts/, notebooks/, reference/, src/pipeline/, Dockerfile, docker-compose.yml    placeholders
```

## Tests

```bash
pytest
```

140 offline tests: OpenAI is replaced by a deterministic fake and Qdrant runs in memory, so no API
calls are made, and a guard stops any test from reaching a real service even with a real `.env`
present. They cover the four functions, the full `answer()` flow (confident answer, fabricated
marker, uncited answer, both kinds of abstention), the evaluation rates and table, the sweep, the
commands and their error messages, and that the question files are valid (every expected fact is in
the story it cites, and the must-abstain topics really are absent from the corpus). They verify the
logic, not answer quality: `python mp3_grounded_qa.py eval` is the real check.

## Deliverables

| File | Purpose |
|---|---|
| `mp3_grounded_qa.py` (+ `src/`, `config/`) | The assistant, with the four functions implemented |
| `mp3_eval.txt` | Output of `python mp3_grounded_qa.py eval` from a real run |
| `mp3_answers.md` | The full answers behind each row of that table, with the sections retrieved for each |
| `data/learner_questions.jsonl` | My 3 questions (2 answerable + 1 must-abstain) |
| `mp3_reflection.md` | Grounding and abstention, citations, reading the table, one surprise |

A 2–3 minute demo (a couple of cited answers and one correct "I don't know") is submitted separately.

## Corpus

The stories are condensed summaries, written in the course authors' own words, of Arthur Conan
Doyle's *The Adventures of Sherlock Holmes* (1892, public domain): The Red-Headed League, The
Speckled Band, The Blue Carbuncle, The Engineer's Thumb, and A Scandal in Bohemia. The plots,
characters and places are public domain; the prose is not Doyle's.
