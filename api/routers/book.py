from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query

from api.kv_store import find_deepest_promising_leaf_display, get_book_db_reader, get_entry, get_queued_jobs
from api.schemas.book import (
    AllowedMovesRequest,
    AllowedMovesResponse,
    BookEntry,
    DepthSearchTargetResponse,
    EvaluateRequest,
    EvaluateResponse,
    JobStatus,
    MoveStr,
    QueuedJob,
    QueueResponse,
    SearchLevel,
    SolvedStatus,
    TopMove,
    UpdatedMove,
)
from api.tasks.book import (
    SEARCH_LEVEL_ITERATIONS,
    SEARCH_LEVEL_MIN_ROOT_VISITS,
    SEARCH_LEVEL_USE_NN,
    SOLVE_LEVEL_SECONDS,
    depth_search,
    estimated_seconds_for,
    evaluate_position,
    is_solve_level,
    parse_expand_limit,
    set_allowed_moves,
    solve_position,
)
from api.zobrist import apply_symmetry, canonicalize, compute_canonical_hash

router = APIRouter(prefix="/pente/book", tags=["book"])


def _to_book_entry(entry: dict, display_moves: list[str], sym: int) -> BookEntry:
    """Map a stored book_db entry ({moves, jobStatus, date_started, result})
    onto the API's BookEntry shape. `result` is the engine's own JSON output
    (see GameUtils::runSearchAndReportJSON) - None if no search has completed
    yet (freshly queued/in-progress, or never evaluated at all). topMoves
    doesn't wait on that, though: allowedMoves (see PUT /allowed-moves) seeds
    the move list regardless, so moves you already know you want to track
    show up - and can be built on immediately via POST - without waiting for
    a search to finish.

    `entry` (and everything reachable from it - result, allowedMoves,
    bookBestMove, child lookups) is always in CANONICAL coordinates - see
    api/kv_store.py's module docstring. `display_moves` is the caller's own
    as-played move list (echoed back verbatim, never the canonical one) and
    `sym` is the symmetry canonicalize() used to get from it to `entry`'s
    frame - every move label this returns to the caller is translated back
    through its inverse via `out()` below, and `entry["moves"]` itself is
    never used for anything the caller sees.
    """
    result = entry.get("result")
    # None (never set via PUT /allowed-moves) means "nothing restricted yet" - allow everything.
    allowed_moves = entry.get("allowedMoves")

    def out(move: str) -> str:
        """Canonical-frame move label -> the caller's own orientation."""
        return apply_symmetry(move, sym, inverse=True)

    def child_entry_for(move: str) -> dict | None:
        """`move` is in `entry`'s own (canonical) frame already - re-
        canonicalize entry["moves"] + [move] fresh rather than assume that
        concatenation is itself canonical (see canonicalize()'s docstring)."""
        _, child_hash, _ = canonicalize(entry["moves"] + [move])
        return get_entry(child_hash)

    def expanded_state(move: str) -> str:
        """Whether `move`'s own child position has already been searched -
        found via its own book_db entry, not anything about this (the
        parent's) search. Matches TopMove.expanded's ExpandedState values.

        Deliberately reports "true" (not "in progress") for a position with
        both a real result *and* a currently-running job - a re-run/deepen
        of an already-searched move - since a still-good older result is
        more useful to show than blanking it out while the new one cooks.
        See child_in_progress for the raw, unmasked signal instead."""
        child = child_entry_for(move)
        if child is None:
            return "false"
        if child.get("result") is not None:
            return "true"
        if child.get("jobStatus") in ("QUEUED", "IN_PROGRESS"):
            return "in progress"
        return "false"  # a bare add_parent_edge stub - recorded as a child, but never queued

    def child_in_progress(move: str) -> bool:
        """Whether `move`'s own child position has a real search job running
        right now - see TopMove.childInProgress."""
        child = child_entry_for(move)
        return child is not None and child.get("jobStatus") in ("QUEUED", "IN_PROGRESS")

    def child_move_count(move: str) -> int:
        """How many moves are already in the allowed-move list of the
        position `move` leads to - 0 if that child has never been touched."""
        child = child_entry_for(move)
        return len(child.get("allowedMoves") or []) if child else 0

    def child_target_visits(move: str) -> int | None:
        """The targetVisits `move`'s own last evaluation was run at - None if
        it's never been evaluated. See TopMove.childTargetVisits."""
        child = child_entry_for(move)
        return child.get("targetVisits") if child else None

    def child_total_visits(move: str) -> int | None:
        """The actual number of visits `move`'s own last search achieved -
        see TopMove.childTotalVisits. None if it's never been evaluated."""
        child = child_entry_for(move)
        result = child.get("result") if child else None
        return result.get("totalVisits") if result else None

    def child_arena_exhausted(move: str) -> bool | None:
        """Whether `move`'s own last search actually ran out of tree-arena
        memory - see TopMove.childArenaExhausted. None if it's never been
        evaluated."""
        child = child_entry_for(move)
        result = child.get("result") if child else None
        return result.get("arenaExhausted") if result else None

    def child_used_nn(move: str) -> bool | None:
        """Whether `move`'s own last evaluation ran with the NN evaluator -
        see TopMove.childUsedNN. None if it's never been evaluated."""
        child = child_entry_for(move)
        return child.get("usedNN", False) if child else None

    def child_best_move_value(move: str) -> float | None:
        """The avgValue of `move`'s own child's best reply, per its own
        independent search - see TopMove.childBestMoveValue. Prefers the
        child's own live bookBestMove/bookBestValue (see
        kv_store.compute_book_best_move) over its frozen result["bestMove"]
        snapshot when available, for the same reason get_book_entry's own
        bestMove/bestValue do - a child's own best reply can change (a move
        removed there, or one of *its* own children's deeper search coming
        in) without the child's own search ever re-running. None if that
        search hasn't produced a result yet, found no legal replies, or (for
        the live case) has no allowed moves at all."""
        child = child_entry_for(move)
        if child is None:
            return None
        if child.get("bookBestMove") is not None:
            best_value = child.get("bookBestValue")
            # bookBestValue is already in the perspective of whoever moved
            # into the child (this position's own mover) - flip it back to
            # the raw, one-more-flip-needed convention this field's
            # existing contract expects (see docs/js/book.js's
            # childValueForViewer).
            return None if best_value is None else -best_value
        result = child.get("result")
        best_move = result.get("bestMove") if result else None
        if not best_move:
            return None
        return next((tm["avgValue"] for tm in result["topMoves"] if tm["move"] == best_move), None)

    def child_status(move: str, engine_status: str) -> str:
        """The freshest known solved status of the position `move` leads to.
        `bookSolvedStatus` uses the exact same "last mover" convention as a
        topMove's own `status` (see ParallelMCTS::backpropagate) - it's just
        potentially fresher, since it can reflect an independent deep search
        of that exact child that happened after - or entirely outside -
        this position's own bounded search. `engine_status` (this search's
        own one-ply read on the move, or "UNSOLVED" for a move it never
        itself explored) is the fallback when the child hasn't been
        touched, or hasn't resolved anything beyond what this search
        already found on its own."""
        child = child_entry_for(move)
        child_book_status = child.get("bookSolvedStatus", "UNSOLVED") if child else "UNSOLVED"
        return child_book_status if child_book_status != "UNSOLVED" else engine_status

    # Two "different" candidate moves from this position can be board-
    # symmetric twins of each other (their child positions share a canonical
    # hash - see kv_store.compute_canonical_hash) even though nothing else
    # here treats them as duplicates. Flag every move after the first seen
    # in its symmetry class, rather than merging/hiding either one - keeps
    # all engine data visible while telling the caller (and the
    # allowed-moves proof logic) that resolving one resolves both.
    seen_canonical: dict[str, str] = {}

    def symmetric_to(move: str) -> str | None:
        canonical_hash, _ = compute_canonical_hash(entry["moves"] + [move])
        if canonical_hash in seen_canonical:
            return out(seen_canonical[canonical_hash])
        seen_canonical[canonical_hash] = move
        return None

    top_moves = [
        TopMove(
            move=out(m["move"]),
            visits=m["visits"],
            prior=m["prior"],
            avgValue=m["avgValue"],
            puct=m["puct"],
            status=child_status(m["move"], m["status"]),
            isAllowed=allowed_moves is None or m["move"] in allowed_moves,
            expanded=expanded_state(m["move"]),
            symmetricTo=symmetric_to(m["move"]),
            childMoveCount=child_move_count(m["move"]),
            childTargetVisits=child_target_visits(m["move"]),
            childInProgress=child_in_progress(m["move"]),
            childBestMoveValue=child_best_move_value(m["move"]),
            childTotalVisits=child_total_visits(m["move"]),
            childArenaExhausted=child_arena_exhausted(m["move"]),
            childUsedNN=child_used_nn(m["move"]),
        )
        for m in (result["topMoves"] if result else [])
    ]

    # A move can be force-included in allowedMoves even though the engine's
    # own search never ranked it highly enough to appear in topMoves (see
    # kv_store.compute_book_solved_status's docstring on why that's allowed) -
    # or hasn't run at all yet - surface those too, with no engine stats to
    # show (avgValue=None - the frontend renders that as "N/A"), so they're
    # visible and queueable instead of only ever affecting solved-status
    # bookkeeping.
    known_moves = {m["move"] for m in (result["topMoves"] if result else [])}
    top_moves += [
        TopMove(
            move=out(move),
            visits=0,
            prior=0.0,
            avgValue=None,
            puct=None,
            status=child_status(move, SolvedStatus.UNSOLVED.value),
            isAllowed=True,
            expanded=expanded_state(move),
            symmetricTo=symmetric_to(move),
            childMoveCount=child_move_count(move),
            childTargetVisits=child_target_visits(move),
            childInProgress=child_in_progress(move),
            childBestMoveValue=child_best_move_value(move),
            childTotalVisits=child_total_visits(move),
            childArenaExhausted=child_arena_exhausted(move),
            childUsedNN=child_used_nn(move),
        )
        for move in (allowed_moves or [])
        if move not in known_moves
    ]

    # bookBestMove/bookBestValue (live, recomputed from the current allowed
    # set and each candidate's freshest known value - see
    # kv_store.compute_book_best_move/propagate_book_status) beat the
    # engine's own result["bestMove"]/["rootAvgValue"] (a frozen snapshot
    # from this position's own last search, which never updates when a move
    # is removed or a child's own deeper search comes in) whenever they're
    # actually available. bookBestMove is only None for an entry that
    # predates this field and hasn't been touched (a set_allowed_moves or
    # evaluate_position call) since - the frozen snapshot is still the best
    # available answer for exactly that case.
    if entry.get("bookBestMove") is not None:
        best_move = entry["bookBestMove"]
        # Rare edge case: the chosen move might itself have no known value at
        # all (every candidate manually added, none evaluated even a ply
        # deep yet) - BookEntry.bestValue isn't Optional, so fall back to a
        # neutral 0.0, same as the no-result-at-all case below.
        best_value = entry.get("bookBestValue")
        if best_value is None:
            best_value = 0.0
    else:
        best_move = result["bestMove"] if result else None
        best_value = result["rootAvgValue"] if result else 0.0

    return BookEntry(
        moves=display_moves,
        jobStatus=entry["jobStatus"],
        totalVisits=result["totalVisits"] if result else 0,
        # bookSolvedStatus (propagated across separately-evaluated children,
        # restricted to allowedMoves - see kv_store.propagate_book_status),
        # not result["solvedStatus"] (that one only reflects what this one
        # bounded search found on its own).
        solvedStatus=entry.get("bookSolvedStatus", "UNSOLVED"),
        bestValue=best_value,
        bestMove=out(best_move) if best_move is not None else None,
        date_started=entry["date_started"],
        topMoves=top_moves,
        targetVisits=entry.get("targetVisits"),
        arenaExhausted=result.get("arenaExhausted") if result else None,
        usedNN=entry.get("usedNN", False),
    )


@router.get("", response_model=BookEntry)
def get_book_entry(
    moves: list[MoveStr] = Query(default=[]),
    level: SearchLevel = SearchLevel.MEDIUM,
    expandLimit: str = Query(default="5"),
) -> BookEntry:
    """Return move evaluation and opening book state for a position.

    `moves` can be in any orientation the caller actually played - it's
    canonicalized here (see api/kv_store.py's module docstring) before
    touching book_db, so a board-symmetric twin of an already-searched
    position is served from that same canonical entry directly, with no
    separate twin-lookup step needed: there is only ever one entry per
    canonical position. Only when that canonical entry has no result at all
    does this queue a fresh evaluation (at `level`/`expandLimit`) and return
    a freshly-QUEUED entry rather than 404ing. `level`/`expandLimit` only
    matter the first time a position is seen - they have no effect once an
    entry (even a bare, unevaluated one) already exists; re-running an
    existing position at a deeper level (or a different expand setting)
    is POST's job.
    """
    try:
        canonical_moves, hash_hex, sym = canonicalize(moves)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        expand_limit = parse_expand_limit(expandLimit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    entry = get_entry(hash_hex)

    # Not just "entry is None": PUT /allowed-moves (and add_parent_edge)
    # create a bare entry - jobStatus "IDLE", no result - for a position
    # that's never actually been queued. Without also catching that case
    # here, such a position could never get evaluated at all: this is the
    # only place that queues one, and "entry is None" alone would never
    # fire again once that bare entry exists. FAILED is included too, so a
    # crashed run gets retried on the next GET rather than staying stuck.
    needs_evaluation = entry is None or (
        entry.get("result") is None and entry.get("jobStatus") not in ("QUEUED", "IN_PROGRESS")
    )
    if needs_evaluation:
        # A SOLVE_* level can't be the one that first populates a brand-new
        # position - a PNS solve never produces topMoves/candidate stats,
        # so the table/board would have nothing to show at all while this
        # tab sits on "Solve" - fall back to the ordinary default level for
        # this one-time auto-queue; the SOLVE_* level still applies to
        # every button click once a real entry exists (see queue_evaluation).
        auto_level = SearchLevel.MEDIUM if is_solve_level(level) else level
        evaluate_position.delay(
            canonical_moves,
            target_visits=SEARCH_LEVEL_ITERATIONS[auto_level],
            use_nn=SEARCH_LEVEL_USE_NN[auto_level],
            min_root_visits=SEARCH_LEVEL_MIN_ROOT_VISITS[auto_level],
            expand_limit=expand_limit,
        )
        entry = {
            **(entry or {}),
            "moves": canonical_moves,
            "jobStatus": JobStatus.QUEUED.value,
            "date_started": (entry or {}).get("date_started") or datetime.now(timezone.utc).isoformat(),
            "result": None,
        }

    return _to_book_entry(entry, display_moves=moves, sym=sym)


@router.post("", response_model=EvaluateResponse)
def queue_evaluation(body: EvaluateRequest) -> EvaluateResponse:
    """Queue an evaluation job for a position - an MCTS search for an
    ordinary level, or a PNS proof-search for a SOLVE_* one (see
    is_solve_level/SOLVE_LEVEL_SECONDS) - the book UI's "Queue"/"Deepen"/
    "Solve" button (same button, same endpoint; only the dispatched task and
    the label differ, based on whichever level is currently selected).

    Doesn't write to book_db itself - only the Celery worker (evaluate_position/
    solve_position) owns writes to it, since RocksDB allows only one
    read-write handle on a given path at a time; see api/kv_store.py.
    canonicalize() still validates the moves up front (a pure call, no
    book_db access - it replays them through the real engine the same way
    compute_hash did) so illegal input fails fast with a 400 instead of
    surfacing later as a failed task. The task itself is always dispatched
    with the canonical form - see api/kv_store.py's module docstring.
    """
    try:
        canonical_moves, _, _ = canonicalize(body.moves)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if is_solve_level(body.level):
        # expandLimit doesn't apply here - a PNS solve never produces
        # topMoves/allowedMoves, only this exact position's solvedStatus
        # (or no change at all - see solve_position).
        task = solve_position.delay(canonical_moves, time_budget_seconds=SOLVE_LEVEL_SECONDS[body.level])
        return EvaluateResponse(job_id=task.id, jobStatus=JobStatus.QUEUED)

    try:
        expand_limit = parse_expand_limit(body.expandLimit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    task = evaluate_position.delay(
        canonical_moves,
        target_visits=SEARCH_LEVEL_ITERATIONS[body.level],
        use_nn=SEARCH_LEVEL_USE_NN[body.level],
        min_root_visits=SEARCH_LEVEL_MIN_ROOT_VISITS[body.level],
        expand_limit=expand_limit,
    )
    return EvaluateResponse(job_id=task.id, jobStatus=JobStatus.QUEUED)


@router.post("/depth-search", response_model=EvaluateResponse)
def queue_depth_search(body: EvaluateRequest) -> EvaluateResponse:
    """Queue a depth_search job: starting from `moves`, the worker itself
    finds and expands the deepest, most-promising not-yet-searched position
    reachable by repeatedly following the book's own current best line - see
    api/tasks/book.py's depth_search and kv_store.find_deepest_promising_leaf.

    Like POST /pente/book, this doesn't write to book_db itself. Queuing
    several of these in a row (without waiting for each to finish) naturally
    walks one level further down the same line each time - see
    depth_search's own docstring for why.
    """
    if is_solve_level(body.level):
        # Depth Solve's own frontier-finding walk (find_deepest_promising_leaf)
        # is built entirely around MCTS iteration counts/the NN evaluator -
        # there's no PNS equivalent of "deepen the current best line" here.
        raise HTTPException(status_code=400, detail="Depth Solve doesn't support PNS solve levels")

    try:
        canonical_moves, _, _ = canonicalize(body.moves)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        expand_limit = parse_expand_limit(body.expandLimit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    task = depth_search.delay(
        canonical_moves,
        target_visits=SEARCH_LEVEL_ITERATIONS[body.level],
        use_nn=SEARCH_LEVEL_USE_NN[body.level],
        min_root_visits=SEARCH_LEVEL_MIN_ROOT_VISITS[body.level],
        expand_limit=expand_limit,
    )
    return EvaluateResponse(job_id=task.id, jobStatus=JobStatus.QUEUED)


@router.get("/depth-search/target", response_model=DepthSearchTargetResponse)
def get_depth_search_target(
    moves: list[MoveStr] = Query(default=[]), level: SearchLevel = SearchLevel.MEDIUM
) -> DepthSearchTargetResponse:
    """Where a Depth Solve queued right now, at `level`, would actually land
    - the book UI's own "jump to it" button, so someone can see the target
    before (or instead of) spending a real search on it. Read-only: unlike
    POST /depth-search, this never dispatches a job or touches book_db -
    see kv_store.find_deepest_promising_leaf_display.
    """
    if is_solve_level(level):
        raise HTTPException(status_code=400, detail="Depth Solve doesn't support PNS solve levels")

    try:
        canonicalize(moves)  # validates `moves` up front, same as every other endpoint here
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    target_moves = find_deepest_promising_leaf_display(
        moves,
        db=get_book_db_reader(),
        target_visits=SEARCH_LEVEL_ITERATIONS[level],
        use_nn=SEARCH_LEVEL_USE_NN[level],
    )
    return DepthSearchTargetResponse(moves=target_moves)


@router.get("/queue", response_model=QueueResponse)
def get_queue() -> QueueResponse:
    """Every evaluate_position job dispatched but not yet finished - the one
    actually searching right now (there's no reliable way to tell which
    entry that is - see kv_store.register_queued_job) included, same as
    everything still waiting its turn - oldest first.

    Global, not scoped to any one position - that's why this isn't just
    another field on GET /pente/book (which is), and why the frontend only
    fetches it for its own separate queue panel rather than on every poll.
    """
    def estimated_seconds(job: dict) -> int | None:
        # A "SOLVE" job's own targetVisits IS its time budget in seconds
        # already (see solve_position's register_queued_job call) - unlike
        # every other job type, where it's an MCTS iteration count that
        # still needs translating via estimated_seconds_for.
        if job.get("jobType") == "SOLVE":
            return job["targetVisits"]
        return estimated_seconds_for(job["targetVisits"], job.get("usedNN", False))

    jobs = [QueuedJob(**job, estimatedSeconds=estimated_seconds(job)) for job in get_queued_jobs()]
    return QueueResponse(count=len(jobs), jobs=jobs)


@router.put("/allowed-moves", response_model=AllowedMovesResponse)
def update_allowed_moves(body: AllowedMovesRequest) -> AllowedMovesResponse:
    """Persist the allowed-move subset for a position.

    `moves` and `allowedMoves` can both be in whatever orientation the
    caller actually played - translated to/from canonical coordinates here,
    the one place that boundary exists (see api/kv_store.py's module
    docstring). Like POST, this is a write and can't touch book_db directly
    from this process (see queue_evaluation's docstring) - it runs via a
    Celery task. Unlike POST, it waits synchronously for that task rather
    than returning a job_id: the response needs the task's result
    (solvedStatus, updatedMoves), and persisting an allowed-move subset plus
    propagating any solved-status change is fast, unlike an actual MCTS
    search.
    """
    try:
        canonical_moves, _, sym = canonicalize(body.moves)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    canonical_allowed_moves = [apply_symmetry(m, sym) for m in body.allowedMoves]
    result = set_allowed_moves.delay(canonical_moves, canonical_allowed_moves).get(timeout=10)

    return AllowedMovesResponse(
        solvedStatus=result["solvedStatus"],
        updatedMoves=[
            UpdatedMove(move=apply_symmetry(m["move"], sym, inverse=True), isAllowed=m["isAllowed"])
            for m in result["updatedMoves"]
        ],
    )
