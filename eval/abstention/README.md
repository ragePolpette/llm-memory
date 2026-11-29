# Abstention eval

Does `recall` return nothing when memory has no answer? Synthetic data only: two
invented projects, 18 memories, 38 questions (14 answerable, 24 not).

```bash
python -m eval.abstention.run            # text only, no network
python -m eval.abstention.run --hybrid   # provider from MEMORY_EMBEDDING_*
python -m eval.abstention.run --hybrid --set holdout --min-similarity 0.55
```

`cases.py` is the set the floor was chosen on, `holdout.py` checks it on questions never
used for that. The table describes `cases.py`. The server setting is
`MEMORY_RECALL_MIN_SIMILARITY`.

Needs SQLite 3.43 or newer, like the v2 store (`contentless_delete`).

| Category | Questions | Right outcome |
|---|---|---|
| answerable | 14 | the expected item is returned |
| off_topic | 6 | nothing: memory never mentions the subject |
| near_miss | 10 | nothing: the subject is there, the requested attribute is not |
| false_premise | 4 | nothing: the question assumes something memory never says |
| isolation | 4 | nothing: the answer is in another project |

It measures retrieval, not whether an agent reading the items says "I don't know".
The set is small and written by one author: use it to compare versions, not as an
absolute score, and do not tune a cut-off on the same questions used to report it.

## Result (2026-11-29, Qwen3 Embedding 8B, 1024 dimensions)

Closest-item similarity: answerable 0.47-0.86, off_topic 0.22-0.41, isolation 0.38-0.52,
false_premise 0.48-0.66, near_miss 0.49-0.83. A floor of 0.55, picked on `cases.py`, rejects
2 of 10 answerable holdout questions: too high. near_miss overlaps answerable: no floor
separates it, the reader has to. The floor is therefore off by default.
