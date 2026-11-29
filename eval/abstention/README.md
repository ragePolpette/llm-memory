# Abstention eval

What signal does `recall` give a caller that must say "I don't know" when memory has no
answer? Saying it is the caller's job; this only measures the signal. Synthetic data only: two
invented projects, 18 memories, 38 questions (14 answerable, 24 not).

```bash
python -m eval.abstention.run            # text only, no network
python -m eval.abstention.run --hybrid   # provider from MEMORY_EMBEDDING_*
python -m eval.abstention.run --hybrid --set holdout
```

`holdout.py` has 8 memories and 2 for isolation, 23 questions. The table describes `cases.py`.

Needs SQLite 3.43 or newer, like the v2 store (`contentless_delete`).

| Category | Questions | Right outcome |
|---|---|---|
| answerable | 14 | the expected item is returned |
| off_topic | 6 | unknown: memory never mentions the subject |
| near_miss | 10 | unknown: the subject is there, the requested attribute is not |
| false_premise | 4 | unknown: the question assumes something memory never says |
| isolation | 4 | unknown: the answer is in another project |

It measures retrieval, not whether an agent reading the items says "I don't know".
The set is small and written by one author: use it to compare versions, not as an
absolute score.

## Result (2026-11-29, Qwen3 Embedding 8B, 1024 dimensions)

Closest-item similarity: answerable 0.47-0.86, off_topic 0.22-0.41, isolation 0.38-0.52,
false_premise 0.48-0.66, near_miss 0.49-0.83. A cut-off at 0.55
would have dropped 2 of 10 answerable holdout questions, and near_miss overlaps answerable
at any value. So recall has no cut-off.
