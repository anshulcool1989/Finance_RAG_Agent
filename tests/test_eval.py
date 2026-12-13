from eval.run_eval import key_match, parse_json, summarize


def test_key_match_handles_number_formats():
    assert key_match("Revenue was ₹1,78,650 crore.", [["178650"]])
    assert key_match("$478.8 billion", [["478834", "478.8"]])
    assert not key_match("Revenue was ₹1,70,000 crore.", [["178650"]])


def test_parse_json_with_prose():
    assert parse_json('Sure: {"faithful": true, "correct": "yes"}')["faithful"] is True


def test_hallucination_rate():
    rows = [
        {"answerable": True, "hallucinated": False, "correct": 1.0, "abstained": False, "judge_faithful": True},
        {"answerable": True, "hallucinated": True, "correct": 0.0, "abstained": False, "judge_faithful": False},
        {"answerable": False, "hallucinated": True, "correct": 0.0, "abstained": False, "judge_faithful": True},
        {"answerable": False, "hallucinated": False, "correct": 1.0, "abstained": True, "judge_faithful": True},
    ]
    s = summarize(rows, retrieval_only=False)
    assert s["hallucination_rate"] == 0.5
    assert s["hallucination_rate_answerable"] == 0.5
    assert s["correct_refusal_rate"] == 0.5
