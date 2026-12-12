"""Router-level tests for /pente/book. Never touches a real Celery broker
(patches evaluate_position.delay) or the real book_db (GET's reads are
redirected to a temporary RocksDB; POST doesn't touch book_db at all - see
queue_evaluation's docstring)."""
import pytest
from fastapi.testclient import TestClient
from rocksdict import Rdict

from api.main import app
from api.schemas.book import SearchLevel
from api.tasks.book import (
    SEARCH_LEVEL_ITERATIONS,
    SEARCH_LEVEL_MIN_ROOT_VISITS,
    SEARCH_LEVEL_USE_NN,
    SOLVE_LEVEL_SECONDS,
    depth_search,
    evaluate_position,
    set_allowed_moves,
    solve_position,
)
from api.zobrist import canonicalize

client = TestClient(app)

# "K10","L9" isn't itself a canonical position (see api/kv_store.py's module
# docstring) - CANONICAL_BASE is its own canonical form. Used wherever a
# fixture writes a book_db entry directly via save_entry and then expects
# GET to echo the exact same move labels straight back: that's only a no-op
# round-trip through the API's inverse-symmetry translation when the query
# position is already canonical (sym=0).
CANONICAL_BASE, _, _ = canonicalize(["K10", "L9"])


def _descend(start_moves, *child_moves):
    """Build a real, canonical-at-every-step move list the same way
    kv_store itself walks from a position to one of its children - a
    canonical prefix plus one more real move isn't itself guaranteed
    canonical, so this re-canonicalizes before each append rather than just
    concatenating onto start_moves."""
    moves = start_moves
    for move in child_moves:
        canonical_moves, _, _ = canonicalize(moves)
        moves = canonical_moves + [move]
    canonical_moves, _, _ = canonicalize(moves)
    return canonical_moves


class _FakeAsyncResult:
    id = "fake-task-id"

    def __init__(self, value=None):
        self._value = value

    def get(self, timeout=None):
        return self._value


def test_post_queues_job(monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.post("/pente/book", json={"moves": ["K10", "L9"], "level": "FAST"})

    assert response.status_code == 200
    assert response.json() == {"job_id": "fake-task-id", "jobStatus": "QUEUED"}
    # Dispatched in canonical coordinates, not the literal request moves -
    # see api/kv_store.py's module docstring.
    assert calls == [
        (
            (CANONICAL_BASE,),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.FAST],
                "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.FAST],
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.FAST],
                "expand_limit": 5,
            },
        )
    ]


def test_post_queues_job_at_very_fast_level(monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.post("/pente/book", json={"moves": ["K10", "L9"], "level": "VERY_FAST"})

    assert response.status_code == 200
    assert calls == [
        (
            (CANONICAL_BASE,),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.VERY_FAST],
                "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.VERY_FAST],
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.VERY_FAST],
                "expand_limit": 5,
            },
        )
    ]


def test_post_defaults_to_medium_level(monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.post("/pente/book", json={"moves": ["K10", "L9"]})

    assert response.status_code == 200
    assert calls == [
        (
            (CANONICAL_BASE,),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.MEDIUM],
                "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.MEDIUM],
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.MEDIUM],
                "expand_limit": 5,
            },
        )
    ]


def test_post_queues_a_solve_job_for_a_solve_level(monkeypatch):
    """A SOLVE_* level (see is_solve_level) must dispatch solve_position,
    not evaluate_position - the same POST /pente/book endpoint, button, and
    EvaluateRequest body, just a different task underneath."""
    calls = []
    monkeypatch.setattr(solve_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue an MCTS job"))

    response = client.post("/pente/book", json={"moves": ["K10", "L9"], "level": "SOLVE_10S"})

    assert response.status_code == 200
    assert response.json() == {"job_id": "fake-task-id", "jobStatus": "QUEUED"}
    assert calls == [
        (
            (CANONICAL_BASE,),
            {"time_budget_seconds": SOLVE_LEVEL_SECONDS[SearchLevel.SOLVE_10S]},
        )
    ]


def test_post_rejects_illegal_move():
    response = client.post("/pente/book", json={"moves": ["K10", "K10"]})

    assert response.status_code == 400


def test_post_queues_job_with_a_custom_expand_limit(monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.post("/pente/book", json={"moves": ["K10", "L9"], "expandLimit": "12"})

    assert response.status_code == 200
    assert calls[0][1]["expand_limit"] == 12


def test_post_queues_job_with_expand_limit_all(monkeypatch):
    """The UI's "all" option (see docs/js/book.js's expandLimit) parses to
    None - see api/tasks/book.py's parse_expand_limit - meaning no cap."""
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.post("/pente/book", json={"moves": ["K10", "L9"], "expandLimit": "all"})

    assert response.status_code == 200
    assert calls[0][1]["expand_limit"] is None


def test_post_rejects_an_invalid_expand_limit(monkeypatch):
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    for bad_value in ["0", "-1", "not-a-number", ""]:
        response = client.post("/pente/book", json={"moves": ["K10", "L9"], "expandLimit": bad_value})
        assert response.status_code == 400, f"expandLimit={bad_value!r} should have been rejected"


def test_post_depth_search_queues_job(monkeypatch):
    calls = []
    monkeypatch.setattr(depth_search, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.post("/pente/book/depth-search", json={"moves": ["K10"], "level": "FAST"})

    assert response.status_code == 200
    assert response.json() == {"job_id": "fake-task-id", "jobStatus": "QUEUED"}
    assert calls == [
        (
            (["K10"],),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.FAST],
                "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.FAST],
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.FAST],
                "expand_limit": 5,
            },
        )
    ]


def test_post_queues_job_at_nn_level(monkeypatch):
    """An NN_* level dispatches with use_nn=True and the level's own
    root-visit floor - see SEARCH_LEVEL_USE_NN/SEARCH_LEVEL_MIN_ROOT_VISITS."""
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.post("/pente/book", json={"moves": ["K10", "L9"], "level": "NN_FAST"})

    assert response.status_code == 200
    assert calls == [
        (
            (CANONICAL_BASE,),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.NN_FAST],
                "use_nn": True,
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.NN_FAST],
                "expand_limit": 5,
            },
        )
    ]


def test_post_depth_search_queues_job_at_nn_level(monkeypatch):
    calls = []
    monkeypatch.setattr(depth_search, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.post("/pente/book/depth-search", json={"moves": ["K10"], "level": "NN_DEEP"})

    assert response.status_code == 200
    assert calls == [
        (
            (["K10"],),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.NN_DEEP],
                "use_nn": True,
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.NN_DEEP],
                "expand_limit": 5,
            },
        )
    ]


def test_post_depth_search_rejects_illegal_move():
    response = client.post("/pente/book/depth-search", json={"moves": ["K10", "K10"]})

    assert response.status_code == 400


def test_post_depth_search_rejects_a_solve_level(monkeypatch):
    """Depth Solve's frontier-finding walk is built entirely around MCTS
    iteration counts - a SOLVE_* level has no equivalent there, so this
    must 400 rather than dispatch anything or KeyError on a dict lookup
    that has no entry for it."""
    monkeypatch.setattr(depth_search, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    response = client.post("/pente/book/depth-search", json={"moves": ["K10"], "level": "SOLVE_2S"})

    assert response.status_code == 400


def test_get_depth_search_target_rejects_a_solve_level():
    response = client.get("/pente/book/depth-search/target", params={"moves": ["K10"], "level": "SOLVE_30S"})

    assert response.status_code == 400


def test_post_depth_search_queues_job_with_a_custom_expand_limit(monkeypatch):
    calls = []
    monkeypatch.setattr(depth_search, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.post("/pente/book/depth-search", json={"moves": ["K10"], "expandLimit": "all"})

    assert response.status_code == 200
    assert calls[0][1]["expand_limit"] is None


def test_post_depth_search_rejects_an_invalid_expand_limit(monkeypatch):
    monkeypatch.setattr(depth_search, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    response = client.post("/pente/book/depth-search", json={"moves": ["K10"], "expandLimit": "nope"})

    assert response.status_code == 400


def test_post_rejects_malformed_move():
    # "P0" is well-formed enough to reach compute_hash but segfaults it (a
    # real gap in PenteGame::makeMove - see test_propagation.py's module
    # docstring); the MoveStr pattern on the schema rejects it before that.
    response = client.post("/pente/book", json={"moves": ["P0"]})

    assert response.status_code == 422


@pytest.fixture
def reader_db(tmp_path, monkeypatch):
    """Redirects GET's book_db reads (api.kv_store.get_entry's default) to a
    temporary RocksDB instead of the real one."""
    db = Rdict(str(tmp_path / "test_book.db"))
    monkeypatch.setattr("api.kv_store.get_book_db_reader", lambda: db)
    yield db
    db.close()


def test_get_queues_evaluation_when_position_unseen(reader_db, monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.get("/pente/book", params={"moves": ["K10", "L9"]})

    assert response.status_code == 200
    body = response.json()
    assert body["moves"] == ["K10", "L9"]  # echoed back in the caller's own orientation, not canonicalized
    assert body["jobStatus"] == "QUEUED"
    assert body["totalVisits"] == 0
    assert body["bestMove"] is None
    assert body["topMoves"] == []
    # Dispatched in canonical coordinates, not the literal request moves.
    assert calls == [
        (
            (CANONICAL_BASE,),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.MEDIUM],
                "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.MEDIUM],
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.MEDIUM],
                "expand_limit": 5,
            },
        )
    ]


def test_get_does_not_requeue_a_position_already_dispatched(reader_db, monkeypatch):
    """Real bug this reproduces: evaluate_position used to leave book_db's
    persisted jobStatus untouched (e.g. still "IDLE") for as long as a
    dispatched job sat waiting behind _search_semaphore - the "QUEUED"
    needs_evaluation checks for was only ever a throwaway dict built for that
    one response, never actually written to book_db. Every GET polled during
    that whole wait saw the same stale status and dispatched *another*
    evaluate_position for the exact same position - see
    evaluate_position's own docstring for the full story."""
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    client.get("/pente/book", params={"moves": ["K10", "L9"]})
    assert len(calls) == 1

    # Simulate evaluate_position's real first action (see its docstring) -
    # the persisted state a position sits in for as long as it's still
    # waiting its turn, well before any result exists.
    from api.kv_store import save_entry

    save_entry(["K10", "L9"], job_status="QUEUED", db=reader_db)

    client.get("/pente/book", params={"moves": ["K10", "L9"]})
    assert len(calls) == 1  # not dispatched again


def test_get_queues_evaluation_at_the_requested_level(reader_db, monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.get("/pente/book", params={"moves": ["K10", "L9"], "level": "FAST"})

    assert response.status_code == 200
    assert calls == [
        (
            (CANONICAL_BASE,),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.FAST],
                "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.FAST],
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.FAST],
                "expand_limit": 5,
            },
        )
    ]


def test_get_falls_back_to_medium_for_a_never_seen_position_at_a_solve_level(reader_db, monkeypatch):
    """A SOLVE_* level can't be what first populates a brand-new position -
    a PNS solve never produces topMoves/candidate stats, so GET's one-time
    auto-queue must fall back to MEDIUM instead of dispatching a solve (or
    KeyError-ing on a dict with no entry for the level)."""
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())
    monkeypatch.setattr(solve_position, "delay", lambda *a, **kw: pytest.fail("shouldn't dispatch a solve"))

    response = client.get("/pente/book", params={"moves": ["K10", "L9"], "level": "SOLVE_10S"})

    assert response.status_code == 200
    assert calls == [
        (
            (CANONICAL_BASE,),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.MEDIUM],
                "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.MEDIUM],
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.MEDIUM],
                "expand_limit": 5,
            },
        )
    ]


def test_get_queues_evaluation_with_a_custom_expand_limit(reader_db, monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    response = client.get("/pente/book", params={"moves": ["K10", "L9"], "expandLimit": "all"})

    assert response.status_code == 200
    assert calls[0][1]["expand_limit"] is None


def test_get_rejects_an_invalid_expand_limit(reader_db, monkeypatch):
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    response = client.get("/pente/book", params={"moves": ["K10", "L9"], "expandLimit": "nope"})

    assert response.status_code == 400


def test_can_queue_a_followup_move_while_parent_is_still_unresolved(reader_db, monkeypatch):
    """The actual workflow this is for: click into a position that's still
    QUEUED/unresolved (GET), build the next move purely from its echoed
    `moves`, and POST that follow-up right away - without waiting for the
    parent's own evaluation to finish."""
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    parent_response = client.get("/pente/book", params={"moves": ["K10"]})
    assert parent_response.status_code == 200
    parent_body = parent_response.json()
    assert parent_body["jobStatus"] == "QUEUED"  # still unresolved - no result, no topMoves to pick from

    followup_moves = parent_body["moves"] + ["L9"]
    followup_response = client.post("/pente/book", json={"moves": followup_moves})

    assert followup_response.status_code == 200
    assert followup_response.json()["jobStatus"] == "QUEUED"
    medium_visits = SEARCH_LEVEL_ITERATIONS[SearchLevel.MEDIUM]
    medium_kwargs = {
        "target_visits": medium_visits,
        "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.MEDIUM],
        "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.MEDIUM],
        "expand_limit": 5,
    }
    # "K10" is itself already canonical, so the parent's dispatch is
    # unaffected - but "K10","L9" isn't, so the follow-up dispatches in its
    # own canonical form.
    assert calls == [
        ((["K10"],), medium_kwargs),  # the parent, queued by GET
        ((CANONICAL_BASE,), medium_kwargs),  # the follow-up, queued by POST
    ]


def test_get_queues_a_bare_entry_left_behind_by_put_allowed_moves(reader_db, monkeypatch):
    """Real bug this reproduces: PUT /allowed-moves (or add_parent_edge)
    creates a bare entry - jobStatus IDLE, no result - for a position that's
    never actually been queued for evaluation. Before this fix, GET's
    auto-queue only checked `entry is None`, which is already false once
    that bare entry exists - so the position could get stuck showing IDLE
    with no result forever, un-fixable by GET alone."""
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())
    # Run the real set_allowed_moves logic (against reader_db) rather than a
    # stub, so PUT actually leaves the bare entry behind, same as it does
    # for real - only the Celery dispatch itself is faked.
    monkeypatch.setattr(
        set_allowed_moves, "delay", lambda *a, **kw: _FakeAsyncResult(set_allowed_moves(*a, db=reader_db, **kw))
    )

    response = client.put("/pente/book/allowed-moves", json={"moves": ["K10"], "allowedMoves": ["L9"]})
    assert response.status_code == 200
    assert calls == []  # PUT itself never queues an evaluation

    response = client.get("/pente/book", params={"moves": ["K10"]})

    assert response.status_code == 200
    body = response.json()
    assert body["jobStatus"] == "QUEUED"
    assert calls == [
        (
            (["K10"],),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.MEDIUM],
                "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.MEDIUM],
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.MEDIUM],
                "expand_limit": 5,
            },
        )
    ]
    # The actual point of allowedMoves showing up in topMoves even with no
    # result yet: "L9" is visible and queueable right now, not after a
    # search finishes.
    assert [m["move"] for m in body["topMoves"]] == ["L9"]
    assert body["topMoves"][0]["isAllowed"] is True


def test_get_retries_a_failed_entry(reader_db, monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult())

    from api.kv_store import save_entry

    save_entry(["K10"], job_status="FAILED", db=reader_db)

    response = client.get("/pente/book", params={"moves": ["K10"]})

    assert response.status_code == 200
    assert response.json()["jobStatus"] == "QUEUED"
    assert calls == [
        (
            (["K10"],),
            {
                "target_visits": SEARCH_LEVEL_ITERATIONS[SearchLevel.MEDIUM],
                "use_nn": SEARCH_LEVEL_USE_NN[SearchLevel.MEDIUM],
                "min_root_visits": SEARCH_LEVEL_MIN_ROOT_VISITS[SearchLevel.MEDIUM],
                "expand_limit": 5,
            },
        )
    ]


def test_get_returns_existing_entry_with_result(reader_db, monkeypatch):
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, db=reader_db)

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    assert response.status_code == 200
    body = response.json()
    assert body["jobStatus"] == "IDLE"
    assert body["totalVisits"] == 1000
    assert body["bestMove"] == "G10"
    assert body["bestValue"] == -0.04
    assert body["topMoves"] == [
        {
            "move": "G10",
            "visits": 786,
            "prior": 0.0417,
            "avgValue": 0.0687,
            "puct": 0.0729,
            "status": "UNSOLVED",
            "isAllowed": True,
            "expanded": "false",
            "symmetricTo": None,
            "childMoveCount": 0,
            "childTargetVisits": None,
            "childInProgress": False,
            "childBestMoveValue": None,
            "childTotalVisits": None,
            "childArenaExhausted": None,
            "childUsedNN": None,
        }
    ]


def test_get_surfaces_allowed_move_outside_top_moves(reader_db, monkeypatch):
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, allowed_moves=["G10", "A1"], db=reader_db)

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    assert response.status_code == 200
    body = response.json()
    assert body["topMoves"] == [
        {
            "move": "G10",
            "visits": 786,
            "prior": 0.0417,
            "avgValue": 0.0687,
            "puct": 0.0729,
            "status": "UNSOLVED",
            "isAllowed": True,
            "expanded": "false",
            "symmetricTo": None,
            "childMoveCount": 0,
            "childTargetVisits": None,
            "childInProgress": False,
            "childBestMoveValue": None,
            "childTotalVisits": None,
            "childArenaExhausted": None,
            "childUsedNN": None,
        },
        {
            "move": "A1",
            "visits": 0,
            "prior": 0.0,
            "avgValue": None,
            "puct": None,
            "status": "UNSOLVED",
            "isAllowed": True,
            "expanded": "false",
            "symmetricTo": None,
            "childMoveCount": 0,
            "childTargetVisits": None,
            "childInProgress": False,
            "childBestMoveValue": None,
            "childTotalVisits": None,
            "childArenaExhausted": None,
            "childUsedNN": None,
        },
    ]


def test_get_reflects_child_expanded_state(reader_db, monkeypatch):
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
            {"move": "H11", "visits": 500, "prior": 0.0417, "avgValue": 0.01, "puct": 0.02, "status": "UNSOLVED"},
            {"move": "J12", "visits": 500, "prior": 0.0417, "avgValue": 0.01, "puct": 0.02, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, db=reader_db)
    # G10 has its own completed search - IN_PROGRESS is fine here since it's
    # already overridden by the result being present.
    save_entry(_descend(CANONICAL_BASE, "G10"), job_status="IDLE", result={"totalVisits": 5}, db=reader_db)
    # H11 is queued/running but hasn't produced a result yet.
    save_entry(_descend(CANONICAL_BASE, "H11"), job_status="IN_PROGRESS", db=reader_db)
    # J12 is left untouched - only a bare add_parent_edge-style stub, never queued.

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    assert response.status_code == 200
    expanded_by_move = {m["move"]: m["expanded"] for m in response.json()["topMoves"]}
    assert expanded_by_move == {"G10": "true", "H11": "in progress", "J12": "false"}


def test_get_reports_child_in_progress_independent_of_a_lingering_result(reader_db, monkeypatch):
    """A re-run/deepen of an already-expanded move leaves its old result in
    place (see save_entry's merge semantics) while jobStatus goes
    IN_PROGRESS - `expanded` deliberately still reads "true" off that old
    result (see test_get_reflects_child_expanded_state), but
    `childInProgress` should still see through to the real, running job."""
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
            {"move": "H11", "visits": 500, "prior": 0.0417, "avgValue": 0.01, "puct": 0.02, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, db=reader_db)
    # G10 is being re-run right now, but still has its old result.
    save_entry(_descend(CANONICAL_BASE, "G10"), job_status="IN_PROGRESS", result={"totalVisits": 5}, db=reader_db)
    # H11 has never been touched at all - genuinely not in progress either.

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    assert response.status_code == 200
    body = response.json()
    in_progress_by_move = {m["move"]: m["childInProgress"] for m in body["topMoves"]}
    assert in_progress_by_move == {"G10": True, "H11": False}
    # And `expanded` is unaffected - still masked by the lingering result.
    assert {m["move"]: m["expanded"] for m in body["topMoves"]} == {"G10": "true", "H11": "false"}


def test_get_prefers_a_childs_own_book_status_over_a_stale_engine_snapshot(reader_db, monkeypatch):
    """Real bug this reproduces: a move ("J11" in production) can fall out of
    the parent's own frozen topMoves snapshot (reported UNSOLVED, or missing
    entirely and shown via the allowedMoves stub) while its own child
    position has since been independently proven SOLVED_LOSS - a decisive
    fact the parent's stale one-ply read has no way to know about on its
    own. The child's current bookSolvedStatus should win."""
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            # G10: this search's own one-ply read still says UNSOLVED, and
            # the child has never been independently searched either.
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, allowed_moves=["G10", "H11"], db=reader_db)
    # H11 fell outside this search's own topMoves (only reachable via the
    # allowedMoves stub) but has since been deeply, independently proven.
    h11_hash = save_entry(
        _descend(CANONICAL_BASE, "H11"),
        job_status="IDLE",
        result={"solvedStatus": "SOLVED_LOSS", "topMoves": []},
        db=reader_db,
    )
    from api.kv_store import propagate_book_status

    propagate_book_status(h11_hash, db=reader_db)

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    assert response.status_code == 200
    status_by_move = {m["move"]: m["status"] for m in response.json()["topMoves"]}
    assert status_by_move == {"G10": "UNSOLVED", "H11": "SOLVED_LOSS"}


def test_get_reports_child_move_count(reader_db, monkeypatch):
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
            {"move": "H11", "visits": 500, "prior": 0.0417, "avgValue": 0.01, "puct": 0.02, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, db=reader_db)
    # G10's own child has 3 moves already in its allowed list.
    save_entry(_descend(CANONICAL_BASE, "G10"), job_status="IDLE", allowed_moves=["A1", "A2", "A3"], db=reader_db)
    # H11 is left untouched - only a bare add_parent_edge-style stub, never queued.

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    assert response.status_code == 200
    count_by_move = {m["move"]: m["childMoveCount"] for m in response.json()["topMoves"]}
    assert count_by_move == {"G10": 3, "H11": 0}


def test_get_reports_child_best_move_value(reader_db, monkeypatch):
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
            {"move": "H11", "visits": 500, "prior": 0.0417, "avgValue": 0.01, "puct": 0.02, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, db=reader_db)
    # G10's own child has its own independent search - its own bestMove
    # ("A2") is what child_best_move_value should read the avgValue of, not
    # its other, non-best candidate ("A1").
    child_result = {
        "totalVisits": 500,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": 0.1,
        "bestMove": "A2",
        "topMoves": [
            {"move": "A1", "visits": 100, "prior": 0.2, "avgValue": -0.5, "puct": 0.1, "status": "UNSOLVED"},
            {"move": "A2", "visits": 400, "prior": 0.3, "avgValue": 0.42, "puct": 0.2, "status": "UNSOLVED"},
        ],
    }
    save_entry(_descend(CANONICAL_BASE, "G10"), job_status="IDLE", result=child_result, db=reader_db)
    # H11 is left untouched - never independently searched.

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    assert response.status_code == 200
    value_by_move = {m["move"]: m["childBestMoveValue"] for m in response.json()["topMoves"]}
    assert value_by_move == {"G10": 0.42, "H11": None}


def test_get_reports_child_best_move_value_using_the_childs_own_live_pick(reader_db, monkeypatch):
    """Real bug this reproduces: G10's own child (a grandchild of K10,L9) has
    itself been searched since G10's own last search, revealing A1 - not the
    engine's frozen pick A2 - is actually G10's own best reply.
    childBestMoveValue used to keep reading A2's raw avgValue (0.42, from
    G10's own frozen result["bestMove"] snapshot) forever, ignoring that
    G10's own live bookBestMove/bookBestValue had already moved on."""
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import propagate_book_status, save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, db=reader_db)

    child_result = {
        "totalVisits": 500,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": 0.1,
        "bestMove": "A2",
        "topMoves": [
            {"move": "A1", "visits": 100, "prior": 0.2, "avgValue": -0.5, "puct": 0.1, "status": "UNSOLVED"},
            {"move": "A2", "visits": 400, "prior": 0.3, "avgValue": 0.42, "puct": 0.2, "status": "UNSOLVED"},
        ],
    }
    g10_hash = save_entry(_descend(CANONICAL_BASE, "G10"), job_status="IDLE", result=child_result, db=reader_db)
    # A2's own child reveals A2 is actually much worse than its frozen
    # one-ply read (0.42) suggested - A1 is G10's real best move once this
    # propagates.
    save_entry(
        _descend(CANONICAL_BASE, "G10", "A2"),
        result={"solvedStatus": "UNSOLVED", "bestMove": "B3", "topMoves": [{"move": "B3", "avgValue": 0.95}]},
        db=reader_db,
    )
    propagate_book_status(g10_hash, db=reader_db)

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    body = response.json()
    assert body["topMoves"][0]["childBestMoveValue"] == -0.5  # A1's live value, not A2's frozen 0.42


def test_get_reports_total_visits_and_arena_exhausted(reader_db, monkeypatch):
    """The actual depth a search reached - and whether it was cut short by
    running out of tree-arena memory - matters independently of the
    requested targetVisits: DEEP/MAX both request the same fixed iteration
    count no matter which machine runs them, so arenaExhausted (not
    targetVisits) is the fact that would actually change if book_db were
    ever moved to a machine with more RAM - see TopMove.childArenaExhausted."""
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 900_000_000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "arenaExhausted": True,
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
            {"move": "H11", "visits": 500, "prior": 0.0417, "avgValue": 0.01, "puct": 0.02, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, db=reader_db)
    # G10's own child ran to completion with room to spare; H11 is untouched.
    child_result = {
        "totalVisits": 2_000_000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": 0.1,
        "bestMove": "A2",
        "arenaExhausted": False,
        "topMoves": [{"move": "A2", "visits": 400, "prior": 0.3, "avgValue": 0.42, "puct": 0.2, "status": "UNSOLVED"}],
    }
    save_entry(_descend(CANONICAL_BASE, "G10"), job_status="IDLE", result=child_result, db=reader_db)

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    assert response.status_code == 200
    body = response.json()
    assert body["arenaExhausted"] is True
    exhausted_by_move = {m["move"]: m["childArenaExhausted"] for m in body["topMoves"]}
    assert exhausted_by_move == {"G10": False, "H11": None}
    visits_by_move = {m["move"]: m["childTotalVisits"] for m in body["topMoves"]}
    assert visits_by_move == {"G10": 2_000_000, "H11": None}


def test_get_reports_target_visits_and_child_target_visits(reader_db, monkeypatch):
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
            {"move": "H11", "visits": 500, "prior": 0.0417, "avgValue": 0.01, "puct": 0.02, "status": "UNSOLVED"},
        ],
    }
    save_entry(
        CANONICAL_BASE, job_status="IDLE", result=result, target_visits=SEARCH_LEVEL_ITERATIONS[SearchLevel.FAST],
        db=reader_db,
    )
    # G10's own child was searched deeper; H11 is left untouched (never evaluated).
    save_entry(
        _descend(CANONICAL_BASE, "G10"), job_status="IDLE", target_visits=SEARCH_LEVEL_ITERATIONS[SearchLevel.DEEP],
        db=reader_db,
    )

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    assert response.status_code == 200
    body = response.json()
    assert body["targetVisits"] == SEARCH_LEVEL_ITERATIONS[SearchLevel.FAST]
    child_target_visits_by_move = {m["move"]: m["childTargetVisits"] for m in body["topMoves"]}
    assert child_target_visits_by_move == {"G10": SEARCH_LEVEL_ITERATIONS[SearchLevel.DEEP], "H11": None}


def test_get_falls_back_to_the_engine_snapshot_when_book_best_move_was_never_computed(reader_db, monkeypatch):
    """An entry from before bookBestMove existed (or one that's simply never
    been touched by set_allowed_moves/evaluate_position since) has no live
    value yet - the engine's own frozen result["bestMove"]/["rootAvgValue"]
    is still the best available answer for exactly that case."""
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
        ],
    }
    save_entry(CANONICAL_BASE, job_status="IDLE", result=result, db=reader_db)  # never propagated

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    body = response.json()
    assert body["bestMove"] == "G10"
    assert body["bestValue"] == -0.04


def test_get_reports_the_live_best_move_once_computed(reader_db, monkeypatch):
    """The actual fix: once propagate_book_status has run (e.g. after a
    move's removed, or a child's own search improves), GET reports the live,
    recomputed best move - not the engine's stale one-ply snapshot."""
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import propagate_book_status, save_entry

    result = {
        "totalVisits": 1000,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": -0.04,
        "bestMove": "G10",
        "topMoves": [
            {"move": "G10", "visits": 786, "prior": 0.0417, "avgValue": 0.0687, "puct": 0.0729, "status": "UNSOLVED"},
            {"move": "H11", "visits": 500, "prior": 0.0417, "avgValue": 0.5, "puct": 0.02, "status": "UNSOLVED"},
        ],
    }
    hash_hex = save_entry(CANONICAL_BASE, job_status="IDLE", result=result, db=reader_db)
    propagate_book_status(hash_hex, db=reader_db)

    response = client.get("/pente/book", params={"moves": CANONICAL_BASE})

    body = response.json()
    assert body["bestMove"] == "H11"  # higher avgValue than the engine's own frozen pick (G10)
    # Flipped from H11's own avgValue (0.5) to match rootAvgValue's own
    # convention - see compute_book_best_move's docstring.
    assert body["bestValue"] == -0.5


def test_get_flags_symmetric_duplicates_within_top_moves(reader_db, monkeypatch):
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import save_entry

    # From an empty board, A1 and A19 are genuine symmetric twins of each
    # other (corner-to-corner reflection); B2 is a separate symmetry class -
    # found empirically the same way as the propagation tests' twin pairs.
    result = {
        "totalVisits": 100,
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": 0.0,
        "bestMove": "A1",
        "topMoves": [
            {"move": "A1", "visits": 50, "prior": 0.1, "avgValue": 0.0, "puct": 0.1, "status": "UNSOLVED"},
            {"move": "A19", "visits": 50, "prior": 0.1, "avgValue": 0.0, "puct": 0.1, "status": "UNSOLVED"},
            {"move": "B2", "visits": 10, "prior": 0.1, "avgValue": 0.0, "puct": 0.1, "status": "UNSOLVED"},
        ],
    }
    save_entry([], job_status="IDLE", result=result, db=reader_db)

    response = client.get("/pente/book", params={"moves": []})

    assert response.status_code == 200
    symmetric_to_by_move = {m["move"]: m["symmetricTo"] for m in response.json()["topMoves"]}
    assert symmetric_to_by_move == {"A1": None, "A19": "A1", "B2": None}


def test_get_translates_a_result_into_the_querys_own_orientation(reader_db, monkeypatch):
    """["A1", "B2"] and ["A19", "B18"] are genuine board-symmetric twins -
    under canonical-only storage, the exact same entry (see
    test_propagation.py), not two entries bridged by a twin lookup. Saving
    under one orientation and querying via the other should find it
    directly and translate its result into the query's own frame, with no
    queueing and no special-cased "twin" step."""
    monkeypatch.setattr(evaluate_position, "delay", lambda *a, **kw: pytest.fail("shouldn't queue a job"))

    from api.kv_store import propagate_book_status, save_entry
    from api.zobrist import apply_symmetry, canonicalize

    # save_entry's contract requires its `result` to already be canonical
    # (see api/kv_store.py's module docstring) - canonicalize the save-side
    # moves up front rather than pass "A1","B2" as-is.
    canonical_moves, _, _ = canonicalize(["A1", "B2"])
    query_moves = ["A19", "B18"]
    candidate_move = "C3"  # already in canonical_moves' own frame
    _, _, query_sym = canonicalize(query_moves)
    expected_move = apply_symmetry(candidate_move, query_sym, inverse=True)

    result = {
        "totalVisits": 100,
        "solvedStatus": "SOLVED_WIN",
        "rootAvgValue": 1.0,
        "bestMove": candidate_move,
        "topMoves": [
            {"move": candidate_move, "visits": 100, "prior": 0.5, "avgValue": 1.0, "puct": None, "status": "SOLVED_WIN"},
        ],
    }
    hash_hex = save_entry(canonical_moves, job_status="IDLE", result=result, db=reader_db)
    propagate_book_status(hash_hex, db=reader_db)

    response = client.get("/pente/book", params={"moves": query_moves})

    assert response.status_code == 200
    body = response.json()
    assert body["solvedStatus"] == "SOLVED_WIN"  # found directly via its canonical hash
    assert body["bestMove"] == expected_move
    assert [m["move"] for m in body["topMoves"]] == [expected_move]


def test_get_rejects_illegal_move(reader_db):
    response = client.get("/pente/book", params={"moves": ["K10", "K10"]})

    assert response.status_code == 400


def test_get_rejects_malformed_move(reader_db):
    response = client.get("/pente/book", params={"moves": ["P0"]})

    assert response.status_code == 422


def test_get_queue_reports_pending_jobs_oldest_first(reader_db):
    from api.kv_store import register_queued_job

    register_queued_job("job1", ["K10"], SEARCH_LEVEL_ITERATIONS[SearchLevel.VERY_FAST], db=reader_db)
    register_queued_job("job2", ["K10", "L9"], SEARCH_LEVEL_ITERATIONS[SearchLevel.FAST], db=reader_db)

    response = client.get("/pente/book/queue")

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert [j["moves"] for j in body["jobs"]] == [["K10"], ["K10", "L9"]]
    assert [j["targetVisits"] for j in body["jobs"]] == [
        SEARCH_LEVEL_ITERATIONS[SearchLevel.VERY_FAST],
        SEARCH_LEVEL_ITERATIONS[SearchLevel.FAST],
    ]
    assert [j["estimatedSeconds"] for j in body["jobs"]] == [5, 30]


def test_get_queue_reports_a_ballpark_estimate_for_a_deep_job(reader_db):
    from api.kv_store import register_queued_job

    register_queued_job("job1", ["K10"], SEARCH_LEVEL_ITERATIONS[SearchLevel.DEEP], db=reader_db)

    response = client.get("/pente/book/queue")

    assert response.json()["jobs"][0]["estimatedSeconds"] == 360


def test_get_queue_disambiguates_nn_and_heuristic_jobs_sharing_an_iteration_count(reader_db):
    """NN_DEEP and VERY_FAST both run 200,000 iterations (see
    SEARCH_LEVEL_ITERATIONS) - estimated_seconds_for must use usedNN, not
    iteration count alone, to tell them apart (see estimated_seconds_for's
    own docstring)."""
    from api.kv_store import register_queued_job

    register_queued_job(
        "job1",
        ["K10"],
        SEARCH_LEVEL_ITERATIONS[SearchLevel.VERY_FAST],
        db=reader_db,
        used_nn=False,
    )
    register_queued_job(
        "job2",
        ["K10", "L9"],
        SEARCH_LEVEL_ITERATIONS[SearchLevel.NN_DEEP],
        db=reader_db,
        used_nn=True,
    )
    assert SEARCH_LEVEL_ITERATIONS[SearchLevel.VERY_FAST] == SEARCH_LEVEL_ITERATIONS[SearchLevel.NN_DEEP]

    response = client.get("/pente/book/queue")

    assert response.status_code == 200
    jobs = response.json()["jobs"]
    assert [j["usedNN"] for j in jobs] == [False, True]
    assert [j["estimatedSeconds"] for j in jobs] == [5, 360]


def test_get_queue_reports_no_estimate_for_a_max_job(reader_db):
    from api.kv_store import register_queued_job

    register_queued_job("job1", ["K10"], SEARCH_LEVEL_ITERATIONS[SearchLevel.MAX], db=reader_db)

    response = client.get("/pente/book/queue")

    assert response.json()["jobs"][0]["estimatedSeconds"] is None


def test_get_queue_reports_a_solve_jobs_own_time_budget_as_its_estimate(reader_db):
    """A "SOLVE" job's targetVisits IS its time budget in seconds already
    (see solve_position's own register_queued_job call) - estimatedSeconds
    must read it straight off, not run it through estimated_seconds_for's
    iteration-count lookup (which would find no match and report None)."""
    from api.kv_store import register_queued_job

    register_queued_job("job1", ["K10"], 10, db=reader_db, job_type="SOLVE")

    response = client.get("/pente/book/queue")

    assert response.status_code == 200
    job = response.json()["jobs"][0]
    assert job["jobType"] == "SOLVE"
    assert job["estimatedSeconds"] == 10


def test_get_queue_is_empty_when_nothing_is_pending(reader_db):
    response = client.get("/pente/book/queue")

    assert response.status_code == 200
    assert response.json() == {"count": 0, "jobs": []}


def test_put_allowed_moves_updates_and_returns_status(monkeypatch):
    # "K10" alone is already canonical (sym 0), so the request's moves and
    # allowedMoves pass through the router's forward/backward symmetry
    # translation unchanged - keeps this test about the HTTP contract, not
    # about re-deriving a particular symmetry's translated labels (see
    # test_get_translates_a_result_into_the_querys_own_orientation for that).
    payload = {"solvedStatus": "UNSOLVED", "updatedMoves": [{"move": "L12", "isAllowed": True}]}
    calls = []
    monkeypatch.setattr(
        set_allowed_moves, "delay", lambda *a, **kw: calls.append((a, kw)) or _FakeAsyncResult(payload)
    )

    response = client.put("/pente/book/allowed-moves", json={"moves": ["K10"], "allowedMoves": ["L12"]})

    assert response.status_code == 200
    assert response.json() == payload
    assert calls == [((["K10"], ["L12"]), {})]


def test_put_allowed_moves_rejects_illegal_move():
    response = client.put("/pente/book/allowed-moves", json={"moves": ["K10", "K10"], "allowedMoves": []})

    assert response.status_code == 400


def test_put_allowed_moves_rejects_malformed_move():
    response = client.put("/pente/book/allowed-moves", json={"moves": ["K10"], "allowedMoves": ["P0"]})

    assert response.status_code == 422
