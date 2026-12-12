"""Fragile by nature: runs the real compiled binary at build/<engine>, built
from this same repo (see README for build steps). Uses a temporary RocksDB
(pytest's tmp_path) so this never touches the real book_db."""
import pytest
from rocksdict import Rdict

from api.engine import ENGINE_DIR
from api.tasks.book import depth_search, evaluate_position, set_allowed_moves, solve_position

pytestmark = pytest.mark.skipif(
    not (ENGINE_DIR / "pente").exists() or not (ENGINE_DIR / "solve").exists(),
    reason="build/pente or build/solve not built; see README for build steps",
)


@pytest.fixture
def db(tmp_path):
    rdict = Rdict(str(tmp_path / "test_book.db"))
    yield rdict
    rdict.close()


def test_evaluate_position_runs_engine_and_persists_result(db):
    # Call the task directly (no broker/worker needed) with few sims.
    result = evaluate_position(["K10", "L9"], target_visits=100, db=db)

    assert result["simulations"] == 100
    assert isinstance(result["bestMove"], str)

    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    _, hash_hex, _ = canonicalize(["K10", "L9"])
    entry = get_entry(hash_hex, db=db)
    assert entry["jobStatus"] == "IDLE"
    assert entry["result"] == result
    assert entry["targetVisits"] == 100  # the requested iteration count, not just what got persisted as `result`


def test_evaluate_position_persists_used_nn(db):
    # use_nn=True (an NN_* level) should be remembered on the entry - see
    # api/schemas/book.py's BookEntry.usedNN - so the frontend can tell an
    # NN result apart from a heuristic one that happened to run the same
    # iteration count (e.g. NN_DEEP and VERY_FAST both run 200,000).
    evaluate_position(["K10", "L9"], target_visits=100, use_nn=True, min_root_visits=10, db=db)

    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    _, hash_hex, _ = canonicalize(["K10", "L9"])
    entry = get_entry(hash_hex, db=db)
    assert entry["usedNN"] is True


def test_evaluate_position_defaults_to_not_used_nn(db):
    evaluate_position(["K10", "L9"], target_visits=100, db=db)

    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    _, hash_hex, _ = canonicalize(["K10", "L9"])
    entry = get_entry(hash_hex, db=db)
    assert entry["usedNN"] is False


def test_evaluate_position_collapses_symmetric_duplicates_from_a_real_search(db):
    """Real-world confirmation, not a fabricated fixture: the forced center
    opening has full 8-fold symmetry, and the engine (no symmetry awareness
    of its own) reliably returns several literal cells with bit-identical
    visits/avgValue/puct at even a modest visit count - see
    kv_store.dedupe_symmetric_moves's own docstring. Persisted topMoves must
    never contain two entries whose children are the same canonical
    position."""
    from api.zobrist import canonicalize

    result = evaluate_position(["K10"], target_visits=50_000, db=db)

    seen_child_hashes = set()
    for m in result["topMoves"]:
        _, child_hash, _ = canonicalize(["K10", m["move"]])
        assert child_hash not in seen_child_hashes, f"{m['move']} is a symmetric duplicate still in topMoves"
        seen_child_hashes.add(child_hash)


def test_evaluate_position_still_finds_five_distinct_candidates_despite_a_symmetric_collision(db, monkeypatch):
    """The standard-queue analogue of
    test_depth_search_still_finds_five_distinct_candidates_despite_a_symmetric_collision:
    L9/L11 are genuine board-symmetric twins of each other relative to a
    lone stone at K10 (see test_zobrist.py's own confirmation of this exact
    pair). Before evaluate_position also asked the engine generously
    (ENGINE_TOP_N_GENEROUS) and deduped before capping, it relied on the
    engine's own default top_n of 5 to decide "the top 5" - so a symmetric
    collision among those 5 silently shrank the position's allowedMoves
    (and so its displayed topMoves, since the frontend only shows
    isAllowed entries) to 4 real options instead of backfilling the
    next-best distinct one.

    The fake below deliberately mimics the engine's own top_n truncation
    (rather than just returning every candidate regardless of what was
    asked for) - otherwise this test couldn't distinguish the fix from the
    bug it's guarding against."""
    from api.kv_store import get_entry
    from api.tasks.book import DEFAULT_EXPAND_LIMIT
    from api.zobrist import canonicalize

    ranked = ["L9", "L11", "K9", "J9", "H9", "G9", "F9"]  # L9/L11: confirmed twins; L9 ranked above L11

    def fake_run_search(moves, iterations, *args, top_n=None, **kwargs):
        return _fake_result_with_moves(ranked[: top_n or 5])  # top_n=None mimics the engine's own default of 5

    monkeypatch.setattr("api.tasks.book.run_search", fake_run_search)

    evaluate_position(["K10"], target_visits=100, db=db)

    _, hash_hex, _ = canonicalize(["K10"])
    allowed = get_entry(hash_hex, db=db)["allowedMoves"]
    assert len(allowed) == DEFAULT_EXPAND_LIMIT
    assert "L11" not in allowed  # L9 (ranked higher) is the twin pair's surviving representative


def test_evaluate_position_respects_a_custom_expand_limit(db, monkeypatch):
    """The UI's "Expand" setting (see docs/js/book.js's expandLimit) caps
    evaluate_position the same way DEFAULT_EXPAND_LIMIT used to, just at
    whatever value the caller actually passes - not hardcoded to 5."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    candidates = [f"A{i}" for i in range(1, 11)]  # 10 distinct, genuinely-empty cells
    monkeypatch.setattr(
        "api.tasks.book.run_search", lambda moves, iterations, *a, **kw: _fake_result_with_moves(candidates)
    )

    evaluate_position(["K10"], target_visits=100, expand_limit=3, db=db)

    _, hash_hex, _ = canonicalize(["K10"])
    allowed = get_entry(hash_hex, db=db)["allowedMoves"]
    assert allowed == candidates[:3]


def test_evaluate_position_expand_limit_none_means_no_cap(db, monkeypatch):
    """expand_limit=None is the UI's "all" option - every one of the
    engine's own reported candidates gets folded into allowedMoves, not
    just DEFAULT_EXPAND_LIMIT of them."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    candidates = [f"A{i}" for i in range(1, 11)]
    monkeypatch.setattr(
        "api.tasks.book.run_search", lambda moves, iterations, *a, **kw: _fake_result_with_moves(candidates)
    )

    evaluate_position(["K10"], target_visits=100, expand_limit=None, db=db)

    _, hash_hex, _ = canonicalize(["K10"])
    allowed = get_entry(hash_hex, db=db)["allowedMoves"]
    assert set(allowed) == set(candidates)


def test_evaluate_position_unregisters_from_the_queue_when_done(db):
    from api.kv_store import get_queued_jobs

    evaluate_position(["K10", "L9"], target_visits=100, db=db)

    assert get_queued_jobs(db=db) == []


def test_evaluate_position_unregisters_from_the_queue_on_failure(db, monkeypatch):
    """The queue registry must not leak an entry forever just because the
    search itself blew up - see evaluate_position's outer finally."""
    from api.kv_store import get_queued_jobs

    def failing_run_search(moves, iterations, *args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("api.tasks.book.run_search", failing_run_search)

    with pytest.raises(RuntimeError):
        evaluate_position(["K10", "L9"], target_visits=100, db=db)

    assert get_queued_jobs(db=db) == []


def test_evaluate_position_discards_a_timed_out_search_instead_of_saving_it(db, monkeypatch):
    """A result that reports timedOut (see ParallelMCTS::search's own
    internal wall-clock timeout) is a real but incomplete sample - every
    candidate move left sitting near-uniformly below whatever floor it was
    supposed to reach, none of them actually differentiated by real
    exploitation. Saving that as the position's result would make a
    half-finished search look like a normal, trustworthy one - it should be
    discarded (treated as FAILED, no result persisted) instead."""
    from api.kv_store import get_entry
    from api.tasks.book import SearchTimedOutError
    from api.zobrist import canonicalize

    def timed_out_run_search(moves, iterations, *args, **kwargs):
        return {
            "solvedStatus": "UNSOLVED",
            "rootAvgValue": 0.0,
            "bestMove": "L9",
            "topMoves": [{"move": "L9", "visits": 1, "prior": 1.0, "avgValue": 0.0, "puct": 0.0, "status": "UNSOLVED"}],
            "timedOut": True,
        }

    monkeypatch.setattr("api.tasks.book.run_search", timed_out_run_search)

    with pytest.raises(SearchTimedOutError):
        evaluate_position(["K10"], target_visits=100, db=db)

    _, hash_hex, _ = canonicalize(["K10"])
    entry = get_entry(hash_hex, db=db)
    assert entry["jobStatus"] == "FAILED"
    assert entry.get("result") is None


def test_evaluate_position_marks_queued_immediately_even_while_waiting_its_turn(db):
    """The actual fix for a real bug: before this write existed, a
    dispatched-but-still-waiting position's persisted jobStatus stayed
    whatever it was *before* being queued (e.g. "IDLE" for a bare stub) for
    the entire time it sat blocked on _search_semaphore under any real
    backlog - long enough for a GET polled during that window to see the
    same stale status and dispatch a *duplicate* evaluate_position for the
    exact same position (see evaluate_position's own docstring, and
    test_router_book.py's test_get_does_not_requeue_a_position_already_dispatched)."""
    import threading

    from api.kv_store import get_entry
    from api.tasks import book as book_tasks
    from api.zobrist import canonicalize

    book_tasks._search_semaphore.acquire()  # simulate another search already in progress
    thread = threading.Thread(
        target=evaluate_position, args=(["K10", "L9"],), kwargs={"target_visits": 100, "db": db}
    )
    try:
        thread.start()
        thread.join(timeout=1)  # never finishes on its own - it's blocked on the semaphore held above
        assert thread.is_alive(), "should still be waiting its turn"

        _, hash_hex, _ = canonicalize(["K10", "L9"])
        entry = get_entry(hash_hex, db=db)
        assert entry["jobStatus"] == "QUEUED"
    finally:
        book_tasks._search_semaphore.release()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_evaluate_position_is_registered_in_the_queue_while_running(db, monkeypatch):
    """Registered from the moment it's dispatched - before it even starts
    searching - so a still-waiting-its-turn job shows up too, not just the
    one actually running (see kv_store.register_queued_job)."""
    import threading
    import time

    from api.kv_store import get_queued_jobs

    started = threading.Event()
    finish = threading.Event()

    def slow_run_search(moves, iterations, *args, **kwargs):
        started.set()
        finish.wait(timeout=5)
        return {
            "simulations": iterations,
            "solvedStatus": "UNSOLVED",
            "rootAvgValue": 0.0,
            "bestMove": None,
            "topMoves": [],
        }

    monkeypatch.setattr("api.tasks.book.run_search", slow_run_search)

    thread = threading.Thread(
        target=evaluate_position, args=(["K10", "L9"],), kwargs={"target_visits": 2_000_000, "db": db}
    )
    thread.start()
    started.wait(timeout=5)

    jobs = get_queued_jobs(db=db)
    assert len(jobs) == 1
    assert jobs[0]["moves"] == ["K10", "L9"]
    assert jobs[0]["targetVisits"] == 2_000_000

    finish.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert get_queued_jobs(db=db) == []


def test_worker_ready_signal_resets_the_queue_registry(db, monkeypatch):
    """The queue registry must start empty on every worker boot - anything
    recorded as in-flight at that moment didn't survive whatever just
    (re)started the process (see api.kv_store.reset_queued_jobs)."""
    import api.tasks.book as book_tasks
    from api.kv_store import get_queued_jobs, register_queued_job

    monkeypatch.setattr(book_tasks, "get_book_db", lambda: db)
    register_queued_job("stale-job", ["K10"], 200_000, db=db)

    book_tasks._reset_queue_registry_on_startup()

    assert get_queued_jobs(db=db) == []


def test_worker_ready_signal_also_resets_stale_job_statuses(db, monkeypatch):
    """The per-position counterpart to the queue-registry reset above - a
    jobStatus stuck at QUEUED/IN_PROGRESS from a dropped job must not
    survive a worker restart either (see api.kv_store.reset_stale_job_
    statuses)."""
    import api.tasks.book as book_tasks
    from api.kv_store import canonicalize, get_entry, save_entry

    monkeypatch.setattr(book_tasks, "get_book_db", lambda: db)
    save_entry(["K10"], job_status="QUEUED", db=db)

    book_tasks._reset_queue_registry_on_startup()

    _, hash_hex, _ = canonicalize(["K10"])
    assert get_entry(hash_hex, db=db)["jobStatus"] == "FAILED"


def test_worker_ready_signal_logs_a_link_for_each_reset_position(db, monkeypatch, caplog):
    """A log line alone ("Reset N stale...") gives a count but no trace back
    to which positions - this checks the per-position link (see
    _book_ui_link) actually gets logged too, so there's something to
    manually re-queue from."""
    import logging

    import api.tasks.book as book_tasks
    from api.kv_store import save_entry

    monkeypatch.setattr(book_tasks, "get_book_db", lambda: db)
    save_entry(["K10"], job_status="IN_PROGRESS", db=db)

    with caplog.at_level(logging.INFO, logger=book_tasks.logger.name):
        book_tasks._reset_queue_registry_on_startup()

    assert f"{book_tasks.settings.book_ui_base_url}/?moves=K10" in caplog.text


def test_book_ui_link_is_the_bare_base_url_for_the_empty_position():
    import api.tasks.book as book_tasks

    assert book_tasks._book_ui_link([]) == book_tasks.settings.book_ui_base_url


def test_evaluate_position_serializes_concurrent_searches(db, monkeypatch):
    """_search_semaphore exists precisely for this: several evaluate_position
    tasks dispatched at once (e.g. via the worker's --pool=threads) must
    never actually run run_search() at the same time - each search assumes
    it can use the whole machine (NUM_THREADS worker threads, ARENA_SIZE_GB
    memory), so running more than one concurrently oversubscribes both.
    run_search is faked out (with an artificial delay to force real overlap
    between threads) rather than run for real here - the point is proving
    mutual exclusion, not exercising the engine again."""
    import threading
    import time

    concurrent = 0
    max_concurrent = 0
    lock = threading.Lock()

    def fake_run_search(moves, iterations, *args, **kwargs):
        nonlocal concurrent, max_concurrent
        with lock:
            concurrent += 1
            max_concurrent = max(max_concurrent, concurrent)
        time.sleep(0.05)
        with lock:
            concurrent -= 1
        return {
            "simulations": iterations,
            "solvedStatus": "UNSOLVED",
            "rootAvgValue": 0.0,
            "bestMove": None,
            "topMoves": [],
        }

    monkeypatch.setattr("api.tasks.book.run_search", fake_run_search)

    threads = [
        threading.Thread(target=evaluate_position, args=([f"A{i + 1}"],), kwargs={"target_visits": 1, "db": db})
        for i in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert all(not t.is_alive() for t in threads), "a thread is still stuck"

    assert max_concurrent == 1


def test_depth_search_expands_the_books_own_best_unexpanded_child(db):
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    evaluate_position(["K10"], target_visits=100, db=db)
    _, root_hash, _ = canonicalize(["K10"])
    root_entry = get_entry(root_hash, db=db)
    best_move = root_entry["bookBestMove"]
    assert best_move is not None  # sanity: the search found at least one candidate

    result = depth_search(["K10"], target_visits=100, db=db)

    assert result["simulations"] == 100
    _, leaf_hash, _ = canonicalize(["K10", best_move])
    leaf_entry = get_entry(leaf_hash, db=db)
    assert leaf_entry["result"] == result
    # The starting position named in the request is never itself touched by
    # this job - only the leaf it found gets a real search.
    assert get_entry(root_hash, db=db)["jobStatus"] == "IDLE"


def _fake_result_with_moves(moves: list[str]) -> dict:
    """A minimal engine-shaped result reporting exactly `moves` as ranked
    candidates, for tests that care about how many of them depth_search
    folds into allowedMoves rather than about real search quality."""
    return {
        "solvedStatus": "UNSOLVED",
        "rootAvgValue": 0.0,
        "bestMove": moves[0],
        "topMoves": [
            {"move": m, "visits": len(moves) - i, "prior": 0.1, "avgValue": 0.0, "puct": 0.0, "status": "UNSOLVED"}
            for i, m in enumerate(moves)
        ],
    }


def test_depth_search_only_adds_the_top_few_candidates_on_our_own_turn(db, monkeypatch):
    """Our own turn is an OR-node for the proof this button is building
    (see depth_search's own docstring) - proving we win only ever needs one
    reply that works, so only DEFAULT_EXPAND_LIMIT of the
    engine's own ranked candidates get added to the leaf's allowedMoves,
    even though the (faked) engine reported far more than that."""
    from api.kv_store import get_entry
    from api.tasks.book import DEFAULT_EXPAND_LIMIT
    from api.zobrist import canonicalize

    candidates = [f"A{i}" for i in range(1, 11)]  # 10 distinct, genuinely-empty cells
    monkeypatch.setattr(
        "api.tasks.book.run_search", lambda moves, iterations, *a, **kw: _fake_result_with_moves(candidates)
    )

    depth_search(["K10"], target_visits=100, db=db)  # 0 moves of ply distance from ["K10"] -> our own turn

    _, hash_hex, _ = canonicalize(["K10"])
    allowed = get_entry(hash_hex, db=db)["allowedMoves"]
    assert len(allowed) == DEFAULT_EXPAND_LIMIT
    assert allowed == candidates[:DEFAULT_EXPAND_LIMIT]


def test_depth_search_respects_a_custom_expand_limit_on_our_own_turn(db, monkeypatch):
    """Same UI "Expand" setting as evaluate_position's own
    test_evaluate_position_respects_a_custom_expand_limit - on our own
    turn (the OR-node case), depth_search's cap follows whatever
    expand_limit the caller passes, not a hardcoded DEFAULT_EXPAND_LIMIT."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    candidates = [f"A{i}" for i in range(1, 11)]
    monkeypatch.setattr(
        "api.tasks.book.run_search", lambda moves, iterations, *a, **kw: _fake_result_with_moves(candidates)
    )

    depth_search(["K10"], target_visits=100, expand_limit=3, db=db)

    _, hash_hex, _ = canonicalize(["K10"])
    allowed = get_entry(hash_hex, db=db)["allowedMoves"]
    assert allowed == candidates[:3]


def test_depth_search_expand_limit_does_not_narrow_the_opponents_turn(db, monkeypatch):
    """The opponent's turn is an AND-node - proving we win needs every
    reply refuted, a soundness requirement the UI's "Expand" setting isn't
    allowed to narrow (see depth_search's own docstring): passing a small
    expand_limit must still add every one of the engine's reported
    candidates once it's the opponent's turn, exactly like the default."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    candidates = [f"A{i}" for i in range(1, 11)]
    monkeypatch.setattr(
        "api.tasks.book.run_search", lambda moves, iterations, *a, **kw: _fake_result_with_moves(candidates)
    )

    depth_search(["K10"], target_visits=100, expand_limit=1, db=db)  # seeds the root (our turn)
    depth_search(["K10"], target_visits=100, expand_limit=1, db=db)  # walks to the opponent's turn

    _, hash_hex, _ = canonicalize(["K10"] + candidates[:1])  # the one child our-turn call actually expanded
    allowed = get_entry(hash_hex, db=db)["allowedMoves"]
    assert set(allowed) == set(candidates)  # every reply, not just 1


def test_depth_search_still_finds_five_distinct_candidates_despite_a_symmetric_collision(db, monkeypatch):
    """L9/L11 are genuine board-symmetric twins of each other relative to a
    lone stone at K10 (see test_zobrist.py's own confirmation of this exact
    pair) - a real collision dedupe_symmetric_moves will actually collapse,
    not a contrived one. If depth_search asked the engine for only its
    default handful of ranked moves on our own turn (rather than the
    generous ENGINE_TOP_N_GENEROUS it actually requests regardless of
    whose turn it is), that collision would silently shrink "the top 5" to
    fewer than 5 real options - the fix is asking generously and letting
    dedup run on the *full* list before allowed_moves_limit ever narrows
    it.

    The fake below deliberately mimics the engine's own top_n truncation
    (rather than just returning every candidate regardless of what was
    asked for, the way the other fakes in this file do) - otherwise this
    test could never actually distinguish the fix from the bug it's
    guarding against: both would see the same untruncated list and produce
    the same 5 distinct moves, since dedupe_symmetric_moves alone doesn't
    care what top_n was requested."""
    from api.kv_store import get_entry
    from api.tasks.book import DEFAULT_EXPAND_LIMIT
    from api.zobrist import canonicalize

    ranked = ["L9", "L11", "K9", "J9", "H9", "G9", "F9"]  # L9/L11: confirmed twins; L9 ranked above L11

    def fake_run_search(moves, iterations, *args, top_n=None, **kwargs):
        return _fake_result_with_moves(ranked[: top_n or 5])  # top_n=None mimics the engine's own default of 5

    monkeypatch.setattr("api.tasks.book.run_search", fake_run_search)

    depth_search(["K10"], target_visits=100, db=db)

    _, hash_hex, _ = canonicalize(["K10"])
    allowed = get_entry(hash_hex, db=db)["allowedMoves"]
    assert len(allowed) == DEFAULT_EXPAND_LIMIT
    assert "L11" not in allowed  # L9 (ranked higher) is the twin pair's surviving representative


def test_depth_search_adds_every_reported_candidate_on_the_opponents_turn(db, monkeypatch):
    """The opponent's turn is an AND-node - proving we win needs every one
    of their replies refuted, so nothing gets trimmed from allowedMoves
    there, no matter how many candidates the engine reports.

    Perspective is relative to *this call's own* starting `moves` - ["K10"]
    itself is "our" turn on the first call (0 plies away), but once it has
    a result, a second depth_search against that same starting `moves`
    walks one ply past it to that child, which is now the opponent's turn
    (odd ply distance) relative to that same starting position."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    candidates = [f"A{i}" for i in range(1, 11)]
    searched_moves = []

    def recording(moves, iterations, *a, **kw):
        searched_moves.append(list(moves))
        return _fake_result_with_moves(candidates)

    monkeypatch.setattr("api.tasks.book.run_search", recording)

    depth_search(["K10"], target_visits=100, db=db)  # seeds the root with a result (bestMove: "A1")
    depth_search(["K10"], target_visits=100, db=db)  # now walks past it to its child

    assert len(searched_moves) == 2
    assert len(searched_moves[1]) == len(searched_moves[0]) + 1  # one ply deeper - the opponent's turn

    _, hash_hex, _ = canonicalize(searched_moves[1])
    allowed = get_entry(hash_hex, db=db)["allowedMoves"]
    assert len(allowed) == len(candidates)
    assert set(allowed) == set(candidates)


def test_depth_search_does_not_redundantly_resolve_the_same_leaf_twice(db, monkeypatch):
    """The whole point of being able to queue several of these in a row: each
    call re-resolves the frontier fresh against whatever the previous one
    just saved, rather than redoing the same work. Note this doesn't have to
    mean "one level deeper than before" on the exact same line every time -
    expanding a move can reveal it's actually worse than a sibling (the same
    backprop that proves any other move wrong), which can make the *next*
    call's best line descend somewhere else entirely; the one real invariant
    worth checking here is that it's never the exact same leaf twice."""
    from api.engine import run_search as real_run_search

    searched_moves = []

    def recording_run_search(moves, iterations, *args, **kwargs):
        searched_moves.append(list(moves))
        return real_run_search(moves, iterations, *args, **kwargs)

    monkeypatch.setattr("api.tasks.book.run_search", recording_run_search)

    evaluate_position(["K10"], target_visits=100, db=db)
    depth_search(["K10"], target_visits=100, db=db)
    depth_search(["K10"], target_visits=100, db=db)

    assert searched_moves[1] != ["K10"]  # never the already-expanded root again
    assert searched_moves[1] != searched_moves[0]  # nor the same leaf the first call just resolved


def test_depth_search_unregisters_from_the_queue_when_done(db):
    from api.kv_store import get_queued_jobs

    depth_search(["K10"], target_visits=100, db=db)

    assert get_queued_jobs(db=db) == []


def test_depth_search_is_registered_under_the_starting_moves_with_its_own_job_type(db, monkeypatch):
    """The registry entry can't show the real leaf - it isn't known until this
    job's own turn at _search_semaphore comes up (see depth_search's
    docstring) - so it's recorded against the starting `moves` instead,
    tagged DEPTH_SEARCH so the frontend doesn't mistake `moves` itself for
    what's actually being searched."""
    import threading

    from api.kv_store import get_queued_jobs

    started = threading.Event()
    finish = threading.Event()

    def slow_run_search(moves, iterations, *args, **kwargs):
        started.set()
        finish.wait(timeout=5)
        return {
            "simulations": iterations,
            "solvedStatus": "UNSOLVED",
            "rootAvgValue": 0.0,
            "bestMove": None,
            "topMoves": [],
        }

    monkeypatch.setattr("api.tasks.book.run_search", slow_run_search)

    thread = threading.Thread(target=depth_search, args=(["K10", "L9"],), kwargs={"target_visits": 100, "db": db})
    try:
        thread.start()
        started.wait(timeout=5)

        jobs = get_queued_jobs(db=db)
        assert len(jobs) == 1
        assert jobs[0]["moves"] == ["K10", "L9"]
        assert jobs[0]["jobType"] == "DEPTH_SEARCH"
    finally:
        finish.set()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_set_allowed_moves_persists_and_reports_status(db):
    moves = ["K10", "L9"]
    # Enough sims that the search reliably produces several distinct top
    # moves (this test needs at least 2 to check both the allowed and
    # disallowed cases) - 100 sims can sometimes collapse to just 1.
    result = evaluate_position(moves, target_visits=1000, db=db)
    known_moves = [m["move"] for m in result["topMoves"]]
    assert len(known_moves) >= 2, "test needs a search with multiple candidate moves"
    allowed_move, disallowed_move = known_moves[0], known_moves[1]

    response = set_allowed_moves(moves, [allowed_move], db=db)

    assert response["solvedStatus"] == result["solvedStatus"]
    assert {"move": allowed_move, "isAllowed": True} in response["updatedMoves"]
    assert {"move": disallowed_move, "isAllowed": False} in response["updatedMoves"]

    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    _, hash_hex, _ = canonicalize(moves)
    entry = get_entry(hash_hex, db=db)
    assert entry["allowedMoves"] == [allowed_move]
    assert entry["result"] == result  # untouched by the allowed-moves update


def test_set_allowed_moves_reports_moves_set_before_any_evaluation(db):
    """Real bug this reproduces: allowedMoves set on a position with no
    result yet (moves + [nextMove] added ad hoc before its own evaluation
    has run) used to come back with an empty updatedMoves - known_moves was
    built only from result["topMoves"], which doesn't exist yet."""
    moves = ["K10"]

    response = set_allowed_moves(moves, ["L9", "K12"], db=db)

    assert response["solvedStatus"] == "UNSOLVED"
    assert response["updatedMoves"] == [
        {"move": "L9", "isAllowed": True},
        {"move": "K12", "isAllowed": True},
    ]


def test_set_allowed_moves_deletes_a_removed_moves_sole_owned_subtree(db):
    """The trash icon's actual contract: removing a move that was only ever
    reachable through this position deletes its data outright, not just
    hides it - see kv_store.delete_position_if_orphaned."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    moves = ["K10"]
    set_allowed_moves(moves, ["L9"], db=db)
    _, l9_hash, _ = canonicalize(moves + ["L9"])
    assert get_entry(l9_hash, db=db) is not None  # sanity: it really exists first

    set_allowed_moves(moves, [], db=db)  # trash L9

    assert get_entry(l9_hash, db=db) is None


def test_set_allowed_moves_only_detaches_a_removed_move_with_another_parent(db):
    """A transposition - simulated here via a second, fabricated parentHashes
    edge (see test_kv_store.py for the same check at the kv_store level):
    removing a move from one parent's allowed set must not destroy data
    another position still legitimately relies on - just detach it."""
    from api.kv_store import add_parent_edge, get_entry
    from api.zobrist import canonicalize

    set_allowed_moves(["K10"], ["L9"], db=db)
    _, l9_hash, _ = canonicalize(["K10", "L9"])
    add_parent_edge(["K10", "L9"], parent_hash="some-other-parent", db=db)  # a second real parent

    set_allowed_moves(["K10"], [], db=db)  # trash L9 from K10's list only

    entry = get_entry(l9_hash, db=db)
    assert entry is not None  # still wanted elsewhere
    assert entry["parentHashes"] == ["some-other-parent"]


def test_evaluate_position_merges_own_top_moves_into_allowed_moves(db):
    """Real bug this reproduces: a move manually added (via set_allowed_moves)
    before its own evaluation finished used to end up as the *only* thing in
    allowedMoves once the search completed - the engine's own top moves
    stayed permanently unapproved (isAllowed: false in the API response)
    unless someone clicked each one by hand. A move the engine itself found
    and ranked should count as allowed by default; opting one out is a
    separate, later PUT that removes it.

    Checks canonical-hash coverage, not literal label survival: "L9" and one
    of the engine's own candidates can genuinely be the same logical reply
    from this fully-symmetric opening (the engine has no symmetry awareness
    of its own - see kv_store.dedupe_symmetric_moves), and when that happens
    the engine's own fresh label wins the literal slot (see
    test_evaluate_position_prefers_a_fresh_engine_label_over_a_stale_symmetric_one)
    - "L9" surviving as *that* logical position stays allowed is the actual
    guarantee, not the exact string "L9"."""
    moves = ["K10"]
    set_allowed_moves(moves, ["L9"], db=db)  # ad hoc, before any evaluation

    result = evaluate_position(moves, target_visits=1000, db=db)
    engine_moves = {m["move"] for m in result["topMoves"]}

    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    entry = get_entry(canonicalize(moves)[1], db=db)
    allowed_child_hashes = {canonicalize(moves + [a])[1] for a in entry["allowedMoves"]}
    assert canonicalize(moves + ["L9"])[1] in allowed_child_hashes  # the ad-hoc move's position survives
    # Every engine-found move is allowed too, same reasoning.
    for move in engine_moves:
        assert canonicalize(moves + [move])[1] in allowed_child_hashes


def test_evaluate_position_prefers_a_fresh_engine_label_over_a_stale_symmetric_one(db, monkeypatch):
    """Real bug this reproduces: K10/J10 and K10/K9 are confirmed board-
    symmetric twins (same canonical child - see test_zobrist.py's own
    confirmation of similar pairs). allowedMoves already had "K9" from an
    earlier approval/search; a fresh search's own topMoves reports the very
    same logical move under the literal label "J10" instead - engines have
    no symmetry awareness of their own (see dedupe_symmetric_moves). Before
    the fix, merging existing_allowed ahead of engine_moves let the stale
    "K9" label win forever: the API would report "K9" as isAllowed (with
    whatever stale/absent stats it had when first added) while "J10" - the
    fresh search's real, current result - stayed isAllowed: false and
    invisible to the frontend's moves table. The fresh label must win."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    moves = ["K10"]
    set_allowed_moves(moves, ["K9"], db=db)  # stale: from some earlier search/approval

    monkeypatch.setattr(
        "api.tasks.book.run_search", lambda moves, iterations, *a, **kw: _fake_result_with_moves(["J10"])
    )
    evaluate_position(moves, target_visits=100, db=db)

    entry = get_entry(canonicalize(moves)[1], db=db)
    assert entry["allowedMoves"] == ["J10"]  # the fresh label, not the stale "K9"


def test_set_allowed_moves_then_evaluate_merges_engine_moves_into_updated_set(db):
    """The other half of the same workflow: once the evaluation this was
    set ahead of actually finishes, a later set_allowed_moves call should
    report both the originally ad-hoc move and whatever the engine itself
    ranked - not lose either side."""
    moves = ["K10"]
    set_allowed_moves(moves, ["L9"], db=db)  # ad hoc, before any evaluation

    result = evaluate_position(moves, target_visits=1000, db=db)
    engine_move = result["topMoves"][0]["move"]

    response = set_allowed_moves(moves, ["L9"], db=db)  # re-set after evaluation finished

    from api.zobrist import canonicalize

    reported_moves = {m["move"] for m in response["updatedMoves"]}
    assert "L9" in reported_moves  # the ad-hoc move is still tracked
    # The engine's own top finding shows up too - either literally, or (this
    # is the fully-symmetric forced opening - see
    # kv_store.dedupe_symmetric_moves) via a board-symmetric twin already
    # tracked as "L9".
    reported_child_hashes = {canonicalize(moves + [m])[1] for m in reported_moves}
    assert canonicalize(moves + [engine_move])[1] in reported_child_hashes


# --- solve_position (PNS proof-search levels - see is_solve_level) ---

# Black F10/G10/H10/J10 is an unstoppable open four (both ends, E10 and K10,
# still empty) with White's replies at A1-A4 just unrelated filler to keep
# turn order correct - same shape as PNSTests.cpp's "PNS proves a forced
# win when an open four is already on the board", expressed as real move
# labels so solve_position can run it through the actual canonicalize()/
# book_db path rather than hand-building a PenteGame. Resolves in a
# handful of PNS nodes (PROVEN almost instantly), so a generous time budget
# costs nothing - this never actually burns it.
_FORCED_WIN_MOVES = ["F10", "A1", "G10", "A2", "H10", "A3", "J10", "A4"]


def test_solve_position_persists_a_proven_result_as_solved_loss(db):
    """PNS's PROVEN means the ATTACKER (White, to move here) forces a win -
    bad for whoever just moved INTO this position (Black, who just played
    A4) - so, in book_db's own "last mover" convention, this position's
    solvedStatus must come out SOLVED_LOSS, not SOLVED_WIN (see
    Solve.cpp's own comment on why PROVEN/DISPROVEN don't map the way
    their names suggest)."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    result = solve_position(_FORCED_WIN_MOVES, time_budget_seconds=5.0, db=db)

    assert result == {"solved": True, "bookSolvedStatus": "SOLVED_LOSS"}

    _, hash_hex, _ = canonicalize(_FORCED_WIN_MOVES)
    entry = get_entry(hash_hex, db=db)
    assert entry["jobStatus"] == "IDLE"
    assert entry["result"]["solvedStatus"] == "SOLVED_LOSS"
    assert entry["bookSolvedStatus"] == "SOLVED_LOSS"  # propagate_book_status picked it straight up


def test_solve_position_leaves_the_entry_unchanged_when_inconclusive(db):
    """A budget too small to prove anything (an ordinary, nowhere-near-
    forced position) must change nothing at all - no result, no
    bookSolvedStatus, just jobStatus settling back to IDLE - not FAILED
    (this isn't an error) and not some half-finished result (there isn't
    one to persist)."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    moves = ["K10"]
    result = solve_position(moves, time_budget_seconds=0.2, db=db)

    assert result == {"solved": False}

    _, hash_hex, _ = canonicalize(moves)
    entry = get_entry(hash_hex, db=db)
    assert entry["jobStatus"] == "IDLE"
    assert entry["result"] is None
    assert entry["bookSolvedStatus"] == "UNSOLVED"


def test_solve_position_preserves_an_existing_mcts_result_while_adding_solvedstatus(db):
    """solve_position must merge into whatever result an earlier MCTS
    evaluate_position already found (topMoves, stats, etc.) rather than
    replacing it outright - a later GET/table render still needs that
    data; only solvedStatus itself should change."""
    from api.kv_store import get_entry
    from api.zobrist import canonicalize

    mcts_result = evaluate_position(_FORCED_WIN_MOVES, target_visits=100, db=db)
    assert mcts_result["topMoves"]  # sanity: a real MCTS result, not an empty stub

    solve_position(_FORCED_WIN_MOVES, time_budget_seconds=5.0, db=db)

    _, hash_hex, _ = canonicalize(_FORCED_WIN_MOVES)
    entry = get_entry(hash_hex, db=db)
    assert entry["result"]["solvedStatus"] == "SOLVED_LOSS"
    assert entry["result"]["topMoves"] == mcts_result["topMoves"]  # untouched, not blown away
