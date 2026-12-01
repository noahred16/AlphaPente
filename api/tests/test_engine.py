"""Fragile by nature: runs the real compiled binary at build/<engine>, built
from this same repo (see README for build steps)."""
import pytest

from api.engine import ENGINE_DIR, run_search

pytestmark = pytest.mark.skipif(
    not (ENGINE_DIR / "pente").exists(),
    reason="build/pente not built; see README for build steps",
)


def test_run_search_returns_engine_json():
    # Few sims: just confirm the subprocess call and JSON parsing work.
    result = run_search(["K10", "L9"], 100)

    assert result["simulations"] == 100
    assert isinstance(result["bestMove"], str)
    assert isinstance(result["topMoves"], list)
    assert result["topMoves"], "expected at least one candidate move"


def test_run_search_with_nn_and_root_visit_floor():
    # use_nn adds -N (NN evaluator); min_root_visits adds -v <n> (forces at
    # least that many visits onto every legal root move) - see run_search's
    # own docstring. A small floor still means more total visits than the
    # requested `iterations` once there are several legal moves, which is
    # exactly the point: confirms both flags actually reached the engine,
    # not just that it didn't crash.
    result = run_search(["K10", "L9"], 100, use_nn=True, min_root_visits=50)

    assert isinstance(result["bestMove"], str)
    assert result["topMoves"]
    assert result["totalVisits"] >= 50 * len(result["topMoves"])
