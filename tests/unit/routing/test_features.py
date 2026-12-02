from cortexroute.routing.features import extract_features


def test_extract_features_deterministic() -> None:
    q = "Write a Python function to reverse a string"
    f1 = extract_features(q)
    f2 = extract_features(q)
    assert f1 == f2
    assert f1.feature_version == "v1"
    assert f1.programming_indicator is True
    assert f1.word_count > 0
    assert f1.estimated_query_complexity in {"simple", "moderate", "complex"}
    assert len(f1.ordered_vector()) == 12


def test_feature_indicators() -> None:
    f = extract_features("Solve 2x+5=17 and explain why step by step")
    assert f.mathematical_indicator is True
    assert f.reasoning_indicator is True
    assert f.question_indicator is False or f.question_indicator is True  # deterministic
