# ADR 0001: Grounded Q&A Design

**Status:** Accepted · **Scope:** MP3 (Week 12), Sherlock Holmes corpus

## Context

MP3 extends the MP2 Mini-RAG pipeline into an assistant that can be trusted: it must cite what it
says, refuse when the documents do not support an answer, and be measured. Four functions are
required (`format_context`, `validate_citations`, `should_abstain`, `evaluate`), with the same
constraints as MP2: OpenAI (`gpt-4o-mini`, `text-embedding-3-small`) and Qdrant only, no frameworks.

## Decisions

| Decision | Choice | Reason |
|---|---|---|
| Pipeline | My MP2 modules (section- and sentence-aware chunking, "Title — Section" embedded with each chunk), not the simpler starter pipeline | The brief allows reusing your own MP2 pipeline; keeps one tested implementation |
| Collection | `mp3_sherlock`, separate from MP2's `mp2_sherlock` | Both projects can share one Qdrant server without touching each other's data |
| Layout | Standard project layout; the four functions sit in `src/rag/generator.py`, `src/rag/retriever.py` and `src/eval/golden.py`, re-exported by `mp3_grounded_qa.py` | Follows the shared scaffold; the entry point keeps the commands the brief asks for |
| Citation format | Excerpts numbered `[1..n]` in the prompt; the answer cites `[n]`; `[1, 2]` is read as 1 and 2 | The model sometimes groups markers |
| Citation check | `used` = markers in 1..n, `invalid` = everything else, so the two lists can never overlap | A fabricated `[7]` must be reported, not silently dropped |
| Abstention | Two layers: a score gate, then the prompt. A reply containing the abstain phrase counts as an abstention | The gate costs nothing and is deterministic; the prompt catches what gets past it. The substring rule is the course starter's |
| Threshold | `RETRIEVAL_THRESHOLD` in `.env`, code default 0.30 (the starter's), validated to 0..1; abstain when the best score is strictly below it. Submitted results use 0.48 | `sweep` on the 9 questions showed the best must-abstain score (0.470) and the lowest answerable best score (0.500) leave only (0.470, 0.500] as a threshold that makes the score gate stop all three; the margin is thin, and the choice is tuned to this question set |
| Top-k | `RETRIEVAL_TOP_K` in `.env`, code default 3, submitted results use 5; a separate name from the capstone's `TOP_K` | At 3 chunks the section holding the answer was often missing and the model correctly refused (grounded rate 0.333); at 5 the hit rate went 0.833 to 1.0 and the grounded rate to 0.667. A shared `.env` must not change this project's results |
| Abstain reason | Every result records `abstain_reason`: `score_gate`, `model` or none | Tuning and the reflection need to know which layer refused |
| Evaluation | Four rates over answerable and must-abstain questions (see the README); undefined rates print `n/a`, never 0 | A missing category must not look like a failure |
| Sweep | Retrieve once and call the model at most once per question, then score every threshold from the cache | The threshold changes neither retrieval nor the model's reply, so a sweep costs the same as one `eval` |
| Diagnostics | Each result records the section of every retrieved chunk, and `mp3_answers.md` lists them for every question | A refusal could not be traced to what was retrieved otherwise |
| Output | Logs go to stderr; the table goes to stdout; `make eval` writes `mp3_eval.txt` through a temp file | A redirected table stays clean, and a failed run cannot overwrite a good result |
| Tests | Fully offline with a guard against real services | Tests must never spend money or touch a shared Qdrant |

## Consequences and limits

- "Grounded" is presence-based: cited, valid and pointing at the expected story. It does not verify
  that the cited excerpt supports each claim; that is checked by reading `mp3_answers.md`.
- The question set is small (6 answerable, 3 must-abstain), so each rate moves in coarse steps.
- A reply that answers part of a question and also contains the abstain phrase is treated as a
  full abstention.
- How well the gate separates answerable from unanswerable questions is a property of the real
  embeddings and is only known from a real run; see `mp3_eval.txt` and the `sweep` output.
- The `api/`, `ui/`, `bin/`, Docker and `reference/` parts of the layout are placeholders; MP3 is a
  command-line project.
