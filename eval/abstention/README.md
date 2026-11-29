# Abstention eval

Does `recall` return nothing when memory has no answer? Synthetic data only: two
invented projects, 18 memories, 38 questions (14 answerable, 24 not).

```bash
python -m eval.abstention.run            # text only, no network
python -m eval.abstention.run --hybrid   # provider from MEMORY_EMBEDDING_*
```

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
