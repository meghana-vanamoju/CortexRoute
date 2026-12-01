from cortexroute.routing.features import extract_features
from cortexroute.routing.ml import MLRouter


def test_ml_train_and_predict() -> None:
    router = MLRouter(seed=42)
    info = router.train()
    assert info.development_only is True
    assert info.evidence_mode == "simulated_synthetic_training"
    assert info.trained is True
    pred, conf, status = router.predict(extract_features("Write Python code to parse JSON"))
    assert status == "ok"
    assert pred in set(info.labels)
    assert conf is None or 0.0 <= conf <= 1.0


def test_ml_missing_data(tmp_path) -> None:  # type: ignore[no-untyped-def]
    router = MLRouter(seed=42)
    p = tmp_path / "empty.json"
    p.write_text('{"rows":[]}', encoding="utf-8")
    rows = router.load_training_data(p)
    assert rows == []
