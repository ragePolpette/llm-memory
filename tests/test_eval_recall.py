from eval.recall.run import rank_of, summarize


def test_rank_is_the_first_item_containing_any_expected_text_ignoring_case():
    items = [{"text": "nothing here"}, {"text": "Use SHM_SIZE: 512m"}, {"text": "shm_size again"}]
    assert rank_of(items, ["shm_size"]) == 2
    assert rank_of(items, ["missing", "nothing"]) == 1
    assert rank_of(items, ["absent"]) is None
    assert rank_of([], ["x"]) is None


def test_summary_counts_hits_at_cutoffs_and_mrr():
    rows = [{"rank": 1, "items": 2, "chars": 100}, {"rank": 3, "items": 4, "chars": 300},
            {"rank": None, "items": 0, "chars": 0}, {"rank": 2, "items": 2, "chars": 200}]
    summary = summarize(rows, 8)
    assert summary["hit@1"] == 0.25 and summary["hit@3"] == 0.75 and summary["hit@8"] == 0.75
    assert round(summary["mrr"], 4) == round((1 + 1 / 3 + 0 + 1 / 2) / 4, 4)
    assert summary["mean_items"] == 2.0 and summary["mean_chars"] == 150.0
