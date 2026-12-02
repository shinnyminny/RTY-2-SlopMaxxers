"""Fairness and privacy guards for the Lichess -> FIDE estimator."""
import inspect, json, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "estimator"))
from model import ALLOWED_INPUTS, pick_perf, predict  # noqa: E402

FORBIDDEN = ["country", "flag", "title", "age", "sex", "gender", "name", "username",
             "federation", "fideId", "bio", "location"]
TOY = {"games_edges": [100, 500],
       "perfs": {"classical": {"a": 300.0, "b": 0.8, "intervals": [{"lo": -200, "hi": 200}] * 3}}}


def test_predict_signature_is_ratings_only():
    params = list(inspect.signature(predict).parameters)
    assert params == ["model", *ALLOWED_INPUTS]
    assert not any(p in FORBIDDEN for p in params)


@pytest.mark.parametrize("field", FORBIDDEN)
def test_predict_rejects_protected_fields(field):
    with pytest.raises(TypeError):
        predict(TOY, perf="classical", rating=1800, games=200, **{field: "x"})


def test_pick_perf_ignores_everything_but_ratings():
    perfs = {"classical": {"rating": 1800, "games": 50, "prov": False}}
    noisy = {**perfs, "country": "IN", "title": "GM", "flag": "IN"}
    assert pick_perf(perfs) == pick_perf(noisy) == ("classical", 1800, 50)


def test_pick_perf_skips_provisional_and_thin():
    perfs = {"classical": {"rating": 1800, "games": 50, "prov": True},
             "rapid": {"rating": 1700, "games": 5}, "blitz": {"rating": 1600, "games": 300}}
    assert pick_perf(perfs) == ("blitz", 1600, 300)


def test_predict_returns_a_range():
    lo, mid, hi = predict(TOY, "classical", 1800, 200)
    assert lo < mid < hi


@pytest.mark.parametrize("name", ["estimator_model.json", "estimator_model_chesscom.json"])
def test_published_model_is_aggregate_only(name):
    path = ROOT / "docs" / "data" / name
    if not path.exists():
        pytest.skip("model not fitted yet")
    data = json.loads(path.read_text())
    assert data["inputs"] == list(ALLOWED_INPUTS)
    text = path.read_text().lower()
    for key in ('"id"', '"username"', '"country"', '"flag"', '"title"', '"rows"'):
        assert key not in text
    for m in data["perfs"].values():
        assert set(m) >= {"a", "b", "intervals", "test_mae", "by_band", "n_test"}


def test_pick_perf_prefers_most_accurate_model():
    model = {"perfs": {"classical": {"test_mae": 300}, "blitz": {"test_mae": 100}}}
    perfs = {"classical": {"rating": 1800, "games": 50}, "blitz": {"rating": 1700, "games": 50}}
    assert pick_perf(perfs, model) == ("blitz", 1700, 50)


def test_chesscom_loader_keeps_only_ratings(tmp_path, monkeypatch):
    import fit
    row = {"fide": 1800, "country": "https://api.chess.com/pub/country/IN", "title": "FM",
           "chess_rapid": {"last": {"rating": 1900, "rd": 50}, "record": {"win": 30, "loss": 10, "draw": 5}},
           "chess_blitz": {"last": {"rating": 1700, "rd": 200}, "record": {"win": 5, "loss": 5, "draw": 0}}}
    f = tmp_path / "cc.ndjson"
    f.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(fit, "CC_STATS", f)
    (r,) = fit.load_chesscom()
    assert set(r) == {"fide", "perfs"}
    assert r["perfs"]["rapid"] == {"rating": 1900, "games": 45, "prov": False}
    assert r["perfs"]["blitz"]["prov"] is True
