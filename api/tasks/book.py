import logging
import threading
import uuid
from urllib.parse import urlencode

from celery.signals import worker_ready
from rocksdict import Rdict

from api.celery_app import celery_app
from api.config import settings
from api.engine import run_search, run_solve
from api.kv_store import (
    add_parent_edge,
    dedupe_symmetric_allowed_moves,
    dedupe_symmetric_moves,
    delete_position_if_orphaned,
    find_deepest_promising_leaf,
    get_book_db,
    get_entry,
    propagate_book_status,
    register_queued_job,
    reset_queued_jobs,
    reset_stale_job_statuses,
    save_entry,
    unregister_queued_job,
)
from api.schemas.book import JobStatus, SearchLevel
from api.zobrist import canonicalize

logger = logging.getLogger(__name__)

# Hardcoded per-level iteration counts - the only search-depth control
# exposed to the UI (see EvaluateRequest.level). VERY_FAST/FAST/MEDIUM target
# real wall-clock times; DEEP and MAX target the arena limit instead
# (900_000_000 was this project's original always-on iteration count, run by
# hand and left to search until the tree arena filled up - not a real time
# budget; MAX's 999_000_000 just aims higher still, for "whatever this
# machine can actually hold in RAM"). Note that this requested count is the
# same regardless of which machine actually runs it - see
# TopMove.childArenaExhausted for the signal that actually varies with a
# machine's own RAM (and so, unlike this dict, wouldn't stay meaningless
# forever if book_db is ever moved to a machine with more of it).
# Calibrated against docker-compose.yml's worker config (NUM_THREADS=6,
# ARENA_SIZE_GB=29), measured directly on an ordinary early-game position
# with that config - per-iteration throughput isn't constant (thread
# startup/tree setup overhead dominates at low iteration counts), so each
# tier was timed on its own rather than scaled from another's sims/sec:
#   ./pente "K10 L9" 200000 -n -j     ->   200,000 sims in ~5s
#   ./pente "K10 L9" 2000000 -n -j    ->   2,000,000 sims in ~30s
#   ./pente "K10 L9" 3000000 -n -j    ->   3,000,000 sims in ~40s (used to extrapolate MEDIUM)
SEARCH_LEVEL_ITERATIONS: dict[SearchLevel, int] = {
    SearchLevel.VERY_FAST: 200_000,  # ~5s
    SearchLevel.FAST: 2_000_000,  # ~30s
    SearchLevel.MEDIUM: 9_000_000,  # ~2min
    SearchLevel.DEEP: 900_000_000,  # arena-bound, not time-bound
    SearchLevel.MAX: 999_000_000,  # this machine's actual ceiling - see the comment above
    # NN levels (see SearchLevel.NN_* and SEARCH_LEVEL_USE_NN/
    # SEARCH_LEVEL_MIN_ROOT_VISITS below): far fewer iterations than their
    # heuristic counterparts, deliberately - the NN evaluator's own policy
    # makes a wide, shallow search stronger than a heuristic's narrow, deep
    # one. NN_DEEP's 200,000 happens to equal VERY_FAST's own count - that's
    # fine, nothing here distinguishes a level by iteration count alone
    # (see SEARCH_LEVEL_USE_NN).
    SearchLevel.NN_VERY_FAST: 10_000,
    SearchLevel.NN_FAST: 50_000,
    SearchLevel.NN_MEDIUM: 100_000,
    SearchLevel.NN_DEEP: 200_000,
}

# Which levels run the NN evaluator (-N) rather than the hand-crafted
# heuristic one - see api/engine.py's run_search. A full dict over every
# SearchLevel member, same convention as SEARCH_LEVEL_ITERATIONS, so a new
# level can't silently fall back to a wrong default.
SEARCH_LEVEL_USE_NN: dict[SearchLevel, bool] = {
    SearchLevel.VERY_FAST: False,
    SearchLevel.FAST: False,
    SearchLevel.MEDIUM: False,
    SearchLevel.DEEP: False,
    SearchLevel.MAX: False,
    SearchLevel.NN_VERY_FAST: True,
    SearchLevel.NN_FAST: True,
    SearchLevel.NN_MEDIUM: True,
    SearchLevel.NN_DEEP: True,
}

# The root-visit floor (-v, see api/engine.py's run_search) each NN level
# pairs with its own low iteration count, so the NN's policy gets a fair
# look at every legal move before PUCT narrows in - 0 (disabled) for every
# non-NN level, which runs the ordinary heuristic PUCT search unchanged.
SEARCH_LEVEL_MIN_ROOT_VISITS: dict[SearchLevel, int] = {
    SearchLevel.VERY_FAST: 0,
    SearchLevel.FAST: 0,
    SearchLevel.MEDIUM: 0,
    SearchLevel.DEEP: 0,
    SearchLevel.MAX: 0,
    SearchLevel.NN_VERY_FAST: 1_000,
    SearchLevel.NN_FAST: 5_000,
    SearchLevel.NN_MEDIUM: 10_000,
    SearchLevel.NN_DEEP: 20_000,
}

# The same empirical benchmarks above, as a rough wall-clock estimate rather
# than an iteration count - used only for the queue's ETA display (see
# estimated_seconds_for/QueuedJob.estimatedSeconds). DEEP gets a rough,
# ballpark figure like the tiers above (not a real benchmark - it's arena-
# bound, so actual time varies by position) since 6 minutes is still a
# reasonable planning number in practice. MAX has none: "whatever this
# machine can actually hold" has no meaningful ceiling to estimate against.
SEARCH_LEVEL_SECONDS: dict[SearchLevel, int | None] = {
    SearchLevel.VERY_FAST: 5,
    SearchLevel.FAST: 30,
    SearchLevel.MEDIUM: 120,
    SearchLevel.DEEP: 360,  # ~6min, a ballpark rather than a benchmark - see above
    SearchLevel.MAX: None,
    # User-supplied estimates (NN levels are too cheap in iterations for
    # the "time a real benchmark" approach above to apply the same way).
    SearchLevel.NN_VERY_FAST: 30,
    SearchLevel.NN_FAST: 60,
    SearchLevel.NN_MEDIUM: 180,
    SearchLevel.NN_DEEP: 360,
}


# The PNS proof-search levels (see SearchLevel.SOLVE_2S/10S/30S) - a time
# budget directly, not an iteration count, so these live in their own dict
# rather than SEARCH_LEVEL_ITERATIONS/SEARCH_LEVEL_SECONDS above (which both
# assume every level maps onto an MCTS run). Every call site that accepts a
# caller-supplied SearchLevel and indexes one of those two dicts must check
# is_solve_level first - see queue_evaluation's own branch in
# api/routers/book.py.
SOLVE_LEVEL_SECONDS: dict[SearchLevel, float] = {
    SearchLevel.SOLVE_2S: 2.0,
    SearchLevel.SOLVE_10S: 10.0,
    SearchLevel.SOLVE_30S: 30.0,
}


def is_solve_level(level: SearchLevel) -> bool:
    """Whether `level` is a PNS proof-search level (SOLVE_2S/10S/30S) rather
    than an ordinary MCTS one - see SOLVE_LEVEL_SECONDS."""
    return level in SOLVE_LEVEL_SECONDS


def estimated_seconds_for(target_visits: int, use_nn: bool = False) -> int | None:
    """Rough wall-clock estimate for a job dispatched at `target_visits` -
    see SEARCH_LEVEL_SECONDS. None if it matches MAX, or (shouldn't happen
    for a job this app itself dispatched) no known level at all.

    `use_nn` disambiguates an iteration count an NN and a non-NN level
    happen to share (e.g. NN_DEEP and VERY_FAST both run 200,000) - see
    SEARCH_LEVEL_USE_NN.
    """
    for level, iterations in SEARCH_LEVEL_ITERATIONS.items():
        if iterations == target_visits and SEARCH_LEVEL_USE_NN[level] == use_nn:
            return SEARCH_LEVEL_SECONDS[level]
    return None

# Each pente search assumes it can use the whole machine - NUM_THREADS worker
# threads, ARENA_SIZE_GB memory (see docker-compose.yml) - so running several
# concurrently massively oversubscribes both. Confirmed in practice: with the
# worker's --pool=threads (needed so fast tasks like set_allowed_moves aren't
# stuck behind a slow evaluate_position - see that service's comment), 8
# concurrent searches each claimed ~29GB of arena, causing system-wide
# thrashing severe enough that set_allowed_moves timed out waiting for a CPU
# slice. This gates only the actual run_search() call below - set_allowed_moves
# and everything else stay unaffected, free to run concurrently on the
# pool's other threads while a search is in progress.
#
# A backlogged evaluate_position just blocks on acquire() below until it's
# its turn - it does NOT retry/reschedule itself. That was tried first (to
# avoid a blocked task occupying a thread-pool slot) but it's real polling:
# every backlogged task wakes up, fails, and re-enqueues itself every couple
# seconds for as long as the current search runs, which is both noisy (a
# burst of retry log lines every cycle, for every backlogged task at once)
# and pointless busywork. A thread blocked on a semaphore costs nothing (no
# CPU, just a sleeping OS thread), so the actual fix is to make sure the
# pool has more threads (see docker-compose.yml's --concurrency) than any
# realistic backlog - anything beyond that genuinely waits, untouched, in
# Redis, which is the real "queue" the backlog stacks up in.
_search_semaphore = threading.Semaphore(1)

# Shared by both evaluate_position and depth_search: request this many
# ranked moves from the engine (run_search's own top_n, -> -t) rather than
# its own default of 5, and always dedupe_symmetric_moves the *full* result
# before any display/allowedMoves cap is applied - see _search_and_save.
# 400 is safely above any real Pente board's legal-move ceiling (19x19 =
# 361 cells), so result["topMoves"] never silently drops a legal move
# before this module even sees it (see ParallelMCTS::toJSON's own
# topN/isElevated).
#
# This matters even for a cap as small as evaluate_position's own
# expand_limit (default DEFAULT_EXPAND_LIMIT) below: a position's board
# symmetry can make two of its genuinely top-ranked moves (e.g.
# mirror-image replies) collapse into the same canonical child once
# dedupe_symmetric_moves runs. Asking the engine for only 5 (or whatever
# the intended cap is) to begin with would let that collision silently
# shrink "the top 5" to 4 or fewer, instead of the cap ever having a real
# top 5 *distinct* candidates to choose from in the first place.
ENGINE_TOP_N_GENEROUS = 400

# The UI's "Expand" setting (see docs/js/book.js's expandLimit): how many
# of a search's own ranked candidates to fold into allowedMoves, or "all"
# (-> None) for no cap at all. Used as:
#   - evaluate_position's own display/allowedMoves cap (see
#     _search_and_save's topmoves_limit directly).
#   - depth_search's cap on an OR-node (our own turn) leaf specifically -
#     see its own docstring for why an AND-node (the opponent's turn)
#     always ignores this and expands every legal reply regardless:
#     that's a soundness requirement of the proof, not a style choice this
#     setting should be able to narrow.
# DEFAULT_EXPAND_LIMIT (5) is both callers' own default when a caller
# doesn't pass expand_limit at all (e.g. a direct test call) - the same
# number this used to be hardcoded to before it became configurable.
DEFAULT_EXPAND_LIMIT = 5


def parse_expand_limit(value: str) -> int | None:
    """Parses the UI's "Expand" setting - a plain digit string (e.g. "5"),
    meaning cap expansion to that many candidates, or the literal string
    "all", meaning no cap - into what evaluate_position/depth_search
    actually take for their own expand_limit: a positive int, or None for
    "no cap". Raises ValueError (same as a bad int() call would) on
    anything else - an empty string, a non-integer, zero, or negative - so
    a router can catch it the same way it already catches canonicalize's
    own ValueError and turn it into a 400.
    """
    if value == "all":
        return None
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"expand limit must be a positive integer or 'all', got {value!r}")
    return parsed


class SearchTimedOutError(RuntimeError):
    """Raised by _search_and_save when the engine's own result reports
    timedOut (see ParallelMCTS::search's internal wall-clock timeout) -
    the tree it returned is a real but incomplete sample (e.g. still
    mid-way through an NN level's own root-visit-floor phase, with every
    candidate move sitting at roughly the same, far-below-floor visit
    count and none of them actually differentiated by real exploitation),
    not the fully-searched result its visit count alone would suggest.
    Treated the same as any other failed search (see _search_and_save's
    except clause below) - never persisted as this position's result, so
    a later request just retries it fresh (see get_book_entry's
    needs_evaluation) instead of the book trusting a half-finished tree."""





def _book_ui_link(moves: list[str]) -> str:
    """A direct link to `moves`' own position in the book UI - matches
    docs/js/book.js's own `?moves=a,b,c` query format (loadMovesFromUrl/
    syncUrl), so pasting this straight into a browser lands on exactly that
    position, ready to re-queue by hand. Only ever built for a log line -
    nothing here parses it back."""
    if not moves:
        return settings.book_ui_base_url
    return f"{settings.book_ui_base_url}/?{urlencode({'moves': ','.join(moves)})}"


@worker_ready.connect
def _reset_queue_registry_on_startup(**kwargs) -> None:
    """Clears the queue registry once, when the worker actually starts
    (rather than merely being imported, e.g. by tests) - see
    kv_store.reset_queued_jobs. Anything recorded as pending at that moment
    is necessarily stale: this process's own dispatch-then-acquire-then-
    finally sequence below is the only thing that ever writes an entry, and
    none of that survives a restart.

    Also flips any position's own jobStatus still stuck at QUEUED/
    IN_PROGRESS back to FAILED (see kv_store.reset_stale_job_statuses) -
    the per-position counterpart to clearing the registry above: the
    registry is just what the queue panel displays, but a position's own
    jobStatus is what the book UI actually reads to decide whether to offer
    a Queue/Deepen/Re-run button for it, and that's exactly as stale here as
    the registry entry was (both are written only as part of the same
    now-gone dispatch). Without this, a job dropped by stopping the worker
    (or the whole stack) mid-run leaves its position permanently reading
    QUEUED/IN_PROGRESS - looking like it's still working - with no way to
    manually send it back through. Logs a direct link (see _book_ui_link)
    to each reset position alongside the summary count, so there's an
    actual trace to go back and re-queue them from, not just a number."""
    db = get_book_db()
    reset_queued_jobs(db=db)
    reset_moves = reset_stale_job_statuses(db=db)
    if reset_moves:
        logger.info("Reset %d stale QUEUED/IN_PROGRESS job status(es) on worker startup", len(reset_moves))
        for moves in reset_moves:
            logger.info("  -> %s", _book_ui_link(moves))


def _search_and_save(
    moves: list[str],
    iterations: int,
    db: Rdict,
    use_nn: bool = False,
    min_root_visits: int = 0,
    top_n: int | None = None,
    topmoves_limit: int | None = None,
    allowed_moves_limit: int | None = None,
) -> dict:
    """Must be called with _search_semaphore already held. Runs the actual
    MCTS search at `moves`, persists IN_PROGRESS/FAILED/the final result, and
    propagates any resulting solved-status/best-move change up the DAG - the
    common second half of both evaluate_position and depth_search, once each
    has settled on both a specific target position and its own turn to
    actually search.

    A result that reports timedOut (see SearchTimedOutError) is treated as a
    failure, not a result: it's real but incomplete, and persisting it would
    make a half-finished search look like a normal, trustworthy one -
    nothing downstream (allowedMoves, propagate_book_status, etc.) ever
    sees it.

    `use_nn`/`min_root_visits` are the NN-level parameters (see
    SEARCH_LEVEL_USE_NN/SEARCH_LEVEL_MIN_ROOT_VISITS) - passed straight
    through to run_search, and `use_nn` is persisted via save_entry's
    used_nn so the book remembers which evaluator produced this result.

    `top_n`/`topmoves_limit`/`allowed_moves_limit` all exist for the same
    reason: this function's own dedupe_symmetric_moves call below must run
    on the engine's *full* reported list before anything narrows it, or a
    position's board symmetry can collapse two genuinely distinct
    top-ranked replies into one canonical child and silently shrink an
    intended "top N" below N real options - see ENGINE_TOP_N_GENEROUS's own
    comment. They apply to two independent things, though:

    - `top_n` controls how many ranked moves the *engine itself* reports
      (passed straight through to run_search) - both evaluate_position and
      depth_search now pass ENGINE_TOP_N_GENEROUS here rather than relying
      on the engine's own default of 5, specifically so the dedupe below
      has the full field to work with. (The engine can still report more
      than asked for regardless - any above-baseline-prior move gets
      included no matter its rank - see ParallelMCTS::toJSON's own
      isElevated.)
    - `topmoves_limit` then caps how many of those reported-and-deduped
      moves actually end up in result["topMoves"] itself (and so in
      whatever's persisted/returned) - evaluate_position passes its own
      `expand_limit` (the UI's "Expand" setting, see its own docstring),
      preserving the old fixed "engine's top 5" display size as that
      setting's own default, just no longer vulnerable to a dedup
      collision shrinking it. depth_search leaves this None: an AND-node leaf's
      every-legal-reply requirement, and an OR-node leaf's own desire to
      keep every elevated candidate visible even outside its
      allowedMoves, both want the full deduped list kept here.
    - `allowed_moves_limit` separately caps how many of those moves get
      folded into allowedMoves specifically - only depth_search's OR-node
      case uses this (topmoves_limit already does the equivalent job for
      evaluate_position, so its own allowed_moves_limit stays None and
      unions in everything topmoves_limit left).
    """
    save_entry(
        moves, job_status=JobStatus.IN_PROGRESS.value, target_visits=iterations, used_nn=use_nn, db=db
    )
    try:
        result = run_search(moves, iterations, use_nn=use_nn, min_root_visits=min_root_visits, top_n=top_n)
        if result.get("timedOut"):
            raise SearchTimedOutError(
                f"engine search timed out at {moves} ({iterations} iterations, use_nn={use_nn}, "
                f"min_root_visits={min_root_visits}) - discarding its incomplete result"
            )
    except Exception:
        save_entry(moves, job_status=JobStatus.FAILED.value, db=db)
        raise

    # The engine itself has no symmetry awareness, so a position with a
    # residual symmetry (the forced center opening, say) routinely explores
    # several literal cells that are actually the same logical choice -
    # collapse those before anything derived from result["topMoves"] gets
    # computed or persisted. See dedupe_symmetric_moves's own docstring.
    result["topMoves"] = dedupe_symmetric_moves(moves, result["topMoves"])
    if topmoves_limit is not None:
        result["topMoves"] = result["topMoves"][:topmoves_limit]

    # A move the engine itself found and ranked is, by definition, in
    # scope for this position's proof - union it into allowedMoves rather
    # than leaving it to require a separate manual approval. Preserves
    # anything already there (e.g. added by hand before this search
    # finished, or kept from a previous search's allowedMoves) - this
    # only ever adds, it never drops a move someone already removed via a
    # later, smaller PUT.
    _, hash_hex_before_save, _ = canonicalize(moves)
    existing_allowed = (get_entry(hash_hex_before_save, db=db) or {}).get("allowedMoves") or []
    engine_moves = [m["move"] for m in result["topMoves"]]
    if allowed_moves_limit is not None:
        engine_moves = engine_moves[:allowed_moves_limit]
    # engine_moves first: dedupe_symmetric_allowed_moves keeps whichever
    # label it sees first per canonical child, and the engine has no
    # symmetry awareness of its own (see dedupe_symmetric_moves above) - a
    # fresh search can land on a different literal label than an older one
    # already sitting in existing_allowed for that exact same logical
    # move. Putting existing_allowed first would let that stale label win
    # forever: isAllowed would stay pinned to the old label (frozen at
    # whatever stats, or lack of them, it had when first added) while the
    # new search's real, current stats sit on a label that never shows as
    # allowed. existing_allowed is still fully preserved afterward for
    # every move this search didn't rediscover - this only changes which
    # literal label wins when both sides name the same canonical child.
    merged_allowed = dedupe_symmetric_allowed_moves(moves, [*engine_moves, *existing_allowed])

    hash_hex = save_entry(moves, job_status=JobStatus.IDLE.value, result=result, allowed_moves=merged_allowed, db=db)

    # Record this position as the parent of every candidate reply it
    # found, then recompute (and, if changed, propagate up) its own
    # book-level solved status - see kv_store.propagate_book_status.
    for top_move in result["topMoves"]:
        add_parent_edge(moves + [top_move["move"]], parent_hash=hash_hex, db=db)
    propagate_book_status(hash_hex, db=db)

    return result


@celery_app.task(name="book.evaluate")
def evaluate_position(
    moves: list[str],
    target_visits: int | None = None,
    db: Rdict | None = None,
    use_nn: bool = False,
    min_root_visits: int = 0,
    expand_limit: int | None = DEFAULT_EXPAND_LIMIT,
) -> dict:
    """Run MCTS evaluation on a position and persist the result in book_db.
    Only one evaluate_position actually searches at a time - see
    _search_semaphore above - regardless of how many are dispatched
    concurrently; jobStatus is set to QUEUED immediately (before even
    acquiring the semaphore) and only flips to IN_PROGRESS once this one
    actually starts, not while merely waiting for a turn.

    That immediate QUEUED write matters beyond just being accurate: it's
    also what stops GET /pente/book (see get_book_entry's needs_evaluation)
    from re-dispatching the exact same still-waiting position on every poll.
    Real bug this reproduces - before this write existed, a position's
    persisted jobStatus stayed whatever it was *before* being queued (e.g.
    "IDLE" for a bare stub) for as long as it sat waiting behind the
    semaphore under any real backlog; every GET polled during that whole
    window saw that same stale status, concluded (wrongly) that nothing had
    been queued yet, and dispatched another evaluate_position for it - the
    same position piling up many duplicate entries in the queue (see
    GET /pente/book/queue), each duplicate making the real backlog longer
    and so the window for yet another duplicate even wider.

    Asks the engine generously (ENGINE_TOP_N_GENEROUS) and caps the result
    back down to `expand_limit` only *after* deduping symmetric duplicates
    - see _search_and_save's own docstring and ENGINE_TOP_N_GENEROUS's
    comment. Without this, a position with any board symmetry (the forced
    center opening, say) could have two of its genuinely top-ranked
    replies collapse into the same canonical child, silently shrinking
    what's supposed to be a real "top N" down to N-1 or fewer distinct
    options instead of backfilling the next-best one.

    `expand_limit` is the UI's own "Expand" setting (see
    docs/js/book.js's expandLimit) - None means no cap at all (every
    elevated candidate the engine reports - see ParallelMCTS::toJSON's own
    isElevated), same meaning it already has in _search_and_save/
    depth_search. Defaults to DEFAULT_EXPAND_LIMIT, same as before this
    was configurable, for a caller (e.g. a direct test call) that doesn't
    pass one at all.

    `db` is a test-only escape hatch (defaults to the real book_db) - it
    isn't JSON-serializable, so never pass it through .delay()/apply_async();
    only call this directly (as tests do) with an explicit db.
    """
    db = db if db is not None else get_book_db()
    iterations = target_visits or SEARCH_LEVEL_ITERATIONS[SearchLevel.DEEP]
    save_entry(moves, job_status=JobStatus.QUEUED.value, db=db)

    # Recorded from the moment this is dispatched - before even acquiring
    # _search_semaphore below - so GET /pente/book/queue can show a job still
    # waiting its turn, not just one actually running. `job_id` only needs to
    # be unique per call, so a fresh uuid (not Celery's own task id) works
    # whether this came through Celery or - as in tests - a direct call.
    job_id = uuid.uuid4().hex
    register_queued_job(job_id, moves, iterations, db=db, used_nn=use_nn)
    try:
        _search_semaphore.acquire()
        try:
            return _search_and_save(
                moves,
                iterations,
                db=db,
                use_nn=use_nn,
                min_root_visits=min_root_visits,
                top_n=ENGINE_TOP_N_GENEROUS,
                topmoves_limit=expand_limit,
            )
        finally:
            _search_semaphore.release()
    finally:
        unregister_queued_job(job_id, db=db)


@celery_app.task(name="book.solve")
def solve_position(moves: list[str], time_budget_seconds: float, db: Rdict | None = None) -> dict:
    """The book UI's "Solve" button (api/routers/book.py's queue_evaluation,
    for a SOLVE_* level - see is_solve_level): run the PNS proof-number
    solver (api/engine.py's run_solve, apps/Solve.cpp) at this exact position
    for up to `time_budget_seconds`, and persist a result ONLY if it reaches
    a real proof. An inconclusive attempt (run_solve's pnsStatus "UNKNOWN" -
    the time budget ran out either way) changes nothing at all beyond
    resetting jobStatus back to IDLE: it's a real, valid attempt that simply
    didn't finish, not a failure, and the position is exactly as searchable
    afterward as it was before - unlike evaluate_position, there's no
    half-finished tree here that would need discarding.

    Solve.cpp's own -j output already does the PROVEN/DISPROVEN ->
    SOLVED_LOSS/SOLVED_WIN translation (see its own comment for why those
    names don't map the way they sound - PNS's "DISPROVEN" doesn't mean
    "proven to lose", only "not proven to win") - this function just reads
    result["solvedStatus"] off it directly, in the exact same "whoever just
    moved into this position" convention result["solvedStatus"] already
    carries when an MCTS search produces it (see
    kv_store.compute_book_solved_status), so a reader there can't tell which
    kind of search proved a given position, nor does it need to.

    Merges that one field into the position's existing `result` dict rather
    than replacing it outright, preserving whatever MCTS topMoves/stats it
    already has (if any) - compute_book_best_move still needs a "topMoves"
    key to exist (even an empty list, for a position that's never had an
    MCTS search at all) to avoid a KeyError.

    `db` is a test-only escape hatch - see evaluate_position's own docstring.
    """
    db = db if db is not None else get_book_db()
    job_id = uuid.uuid4().hex
    # targetVisits means seconds, not an iteration count, for a "SOLVE" job -
    # see QueuedJob.jobType's own docstring and get_queue's handling of it.
    register_queued_job(job_id, moves, int(time_budget_seconds), db=db, job_type="SOLVE")
    try:
        _search_semaphore.acquire()
        try:
            save_entry(moves, job_status=JobStatus.IN_PROGRESS.value, db=db)
            try:
                solve_result = run_solve(moves, time_budget_seconds)
            except Exception:
                save_entry(moves, job_status=JobStatus.FAILED.value, db=db)
                raise

            if solve_result["pnsStatus"] == "UNKNOWN":
                save_entry(moves, job_status=JobStatus.IDLE.value, db=db)
                return {"solved": False}

            solved_status = solve_result["solvedStatus"]
            _, hash_hex, _ = canonicalize(moves)
            existing_result = (get_entry(hash_hex, db=db) or {}).get("result") or {"topMoves": []}
            merged_result = {**existing_result, "solvedStatus": solved_status}
            hash_hex = save_entry(moves, job_status=JobStatus.IDLE.value, result=merged_result, db=db)
            propagate_book_status(hash_hex, db=db)
            return {"solved": True, "bookSolvedStatus": solved_status}
        finally:
            _search_semaphore.release()
    finally:
        unregister_queued_job(job_id, db=db)


@celery_app.task(name="book.depth_search")
def depth_search(
    moves: list[str],
    target_visits: int | None = None,
    db: Rdict | None = None,
    use_nn: bool = False,
    min_root_visits: int = 0,
    expand_limit: int | None = DEFAULT_EXPAND_LIMIT,
) -> dict:
    """The book UI's "Depth Solve" button. Find the most-promising position
    reachable from `moves` by repeatedly following the book's own current
    best-known move (see kv_store.find_deepest_promising_leaf), then run the
    exact same search-and-save path evaluate_position does, just against
    that computed target instead of one the caller names directly - except
    for how many new candidate moves get folded into that leaf's own
    allowedMoves, which is where "solve" differs from a plain search.

    `moves` - wherever the button was actually pressed - is "us": the side
    this call is trying to prove a result for. Whose turn it is at the
    eventual leaf then alternates strictly with ply distance from `moves`
    (Pente has no pass), so it's derived, not tracked: even distance is our
    own turn again, odd is the opponent's. That distinction decides how
    many of the leaf's own ranked replies get added to its allowedMoves -
    see kv_store.compute_book_solved_status/combine_child_statuses for why
    the two sides need different treatment here:
      - Our own turn is an OR-node: proving *we* win only ever needs one
        reply that works, so only the top `expand_limit` candidates get
        added (via _search_and_save's allowed_moves_limit) - the UI's own
        "Expand" setting (see evaluate_position's own docstring), same
        meaning and same DEFAULT_EXPAND_LIMIT default. None (the UI's
        "all" option) removes the narrowing below entirely. Capping here
        is a deliberate, *unsound* narrowing for the other direction,
        though - if every one of those candidates turns out lost,
        propagate_book_status will conclude this node (and everything
        above it) is a proven loss, even though some untried next move
        might actually have won. That's a known, accepted limitation (same
        as the rest of this book's curation model): fix a wrongly-declared
        loss by hand, via PUT /allowed-moves, same as any other move the
        engine didn't rank highly enough to surface on its own.
      - The opponent's turn is an AND-node: proving *we* win here needs
        every one of their replies refuted, so no cap is applied at all
        (allowed_moves_limit=None) regardless of `expand_limit` - every
        legal reply gets added. Unlike the OR side, this isn't a style
        choice the UI's setting should be able to narrow: skipping a
        refutation here would make the resulting WIN claim unsound, not
        just a different curation tradeoff.

    Either way, ENGINE_TOP_N_GENEROUS (run_search's own top_n) is requested
    regardless of whose turn it is - not just for the AND case.
    dedupe_symmetric_moves runs on the engine's *full* reported list before
    either cap applies (see _search_and_save), and this position's own
    board symmetry can make two genuinely distinct top-ranked replies
    (mirror images of each other) collapse into a single canonical child -
    asking the engine for only its default handful up front, on the OR
    side, would let a dedup collision silently shrink "the top 5" to 4 or
    fewer rather than ever seeing 5 real distinct options to choose from.
    Asking generously and letting allowed_moves_limit do the narrowing
    afterward costs nothing extra: top_n only controls how much of the
    engine's already-computed tree gets serialized into JSON, not how much
    work the search itself does (see ParallelMCTS::toJSON). This leaf's own
    result["topMoves"] is left at its full deduped length regardless
    (topmoves_limit=None) - unlike evaluate_position's own capped display,
    a Depth Solve leaf wants every elevated candidate visible, even the
    ones that don't make allowedMoves on the OR side.

    That target isn't always the frontier leaf: find_deepest_promising_leaf
    stops early at the shallowest position along the way whose existing
    result this call's own `iterations`/`use_nn` would actually deepen (see
    kv_store.can_deepen_entry) - e.g. a node only ever searched with the
    heuristic evaluator, now that an NN-level search is selected. Re-running
    a shallow node with a materially better search is worth more than
    pushing an already-well-searched line one more ply deeper, which is why
    that check runs top-down and wins over continuing to the leaf.

    The registry entry (see register_queued_job) is recorded against the
    starting `moves`, not the eventual leaf - the leaf isn't known, and can
    change, until this job's own turn at _search_semaphore actually comes
    up. That's also why the traversal itself happens only *after*
    acquire() below, not before it alongside the dispatch-time QUEUED write
    evaluate_position does: queuing several of these back-to-back (e.g.
    clicking the UI's Depth Solve button repeatedly) dispatches them all
    against the very same starting `moves`, but each one only resolves its
    own actual frontier once it's actually its turn to search - by which
    point any earlier one from the same batch has already finished and
    saved - so the second click naturally lands one level deeper than the
    first instead of redundantly re-searching the same leaf.

    `db` is a test-only escape hatch - see evaluate_position's own docstring.
    """
    db = db if db is not None else get_book_db()
    iterations = target_visits or SEARCH_LEVEL_ITERATIONS[SearchLevel.DEEP]

    job_id = uuid.uuid4().hex
    register_queued_job(job_id, moves, iterations, db=db, job_type="DEPTH_SEARCH", used_nn=use_nn)
    try:
        _search_semaphore.acquire()
        try:
            leaf_moves = find_deepest_promising_leaf(moves, db=db, target_visits=iterations, use_nn=use_nn)
            is_our_turn = (len(leaf_moves) - len(moves)) % 2 == 0
            return _search_and_save(
                leaf_moves,
                iterations,
                db=db,
                use_nn=use_nn,
                min_root_visits=min_root_visits,
                top_n=ENGINE_TOP_N_GENEROUS,
                allowed_moves_limit=expand_limit if is_our_turn else None,
            )
        finally:
            _search_semaphore.release()
    finally:
        unregister_queued_job(job_id, db=db)


@celery_app.task(name="book.set_allowed_moves")
def set_allowed_moves(moves: list[str], allowed_moves: list[str], db: Rdict | None = None) -> dict:
    """Persist the allowed-move subset for a position (doesn't touch its
    jobStatus/result - see save_entry's merge semantics), recompute its
    book-level solved status against the new set and propagate any change up
    the parent DAG, then report back the result.

    A move newly added here gets a real parentHashes edge too (add_parent_edge),
    just like a move the engine's own search discovers - not just for
    evaluate_position's benefit, but so a *later* removal can trust
    parentHashes enough to know whether this was the move's only real parent
    (see delete_position_if_orphaned) rather than always assuming it was
    never wanted anywhere else. A move dropped from the set is exactly that
    removal: its subtree is deleted outright if this was its sole parent,
    or just detached (parentHashes shrinks by one) if some other position
    still legitimately has it in its own allowedMoves.
    """
    db = db if db is not None else get_book_db()
    _, hash_hex, _ = canonicalize(moves)
    # Deduping both sides (not just the incoming list) means a position that
    # already has stale symmetric duplicates in its stored allowedMoves (from
    # before this check existed) self-heals the next time it's touched here,
    # rather than persisting forever - same self-healing spirit as the rest
    # of this codebase's approach to schema/behavior changes.
    previously_allowed = dedupe_symmetric_allowed_moves(
        moves, (get_entry(hash_hex, db=db) or {}).get("allowedMoves") or []
    )
    allowed_moves = dedupe_symmetric_allowed_moves(moves, allowed_moves)

    hash_hex = save_entry(moves, allowed_moves=allowed_moves, db=db)

    for added_move in allowed_moves:
        if added_move not in previously_allowed:
            add_parent_edge(moves + [added_move], parent_hash=hash_hex, db=db)
    for removed_move in previously_allowed:
        if removed_move not in allowed_moves:
            _, child_hash, _ = canonicalize(moves + [removed_move])
            delete_position_if_orphaned(child_hash, parent_hash=hash_hex, db=db)

    propagate_book_status(hash_hex, db=db)
    entry = get_entry(hash_hex, db=db)

    # Union of the engine's own ranked candidates (once they exist) and the
    # allowedMoves just set - not just the former, or a position with no
    # result yet (this task doesn't itself evaluate anything - see
    # queue_evaluation's docstring) would always report back an empty
    # updatedMoves, even though allowedMoves was just persisted for real.
    # dict.fromkeys: union, de-duplicated, order-preserving.
    result = entry.get("result")
    engine_moves = [m["move"] for m in result["topMoves"]] if result else []
    known_moves = list(dict.fromkeys([*engine_moves, *allowed_moves]))

    return {
        "solvedStatus": entry["bookSolvedStatus"],
        "updatedMoves": [{"move": m, "isAllowed": m in allowed_moves} for m in known_moves],
    }
