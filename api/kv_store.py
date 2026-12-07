import json
import logging
import threading
from datetime import datetime, timezone

from rocksdict import AccessType, Rdict

from api.config import settings
from api.zobrist import apply_symmetry, canonicalize

logger = logging.getLogger(__name__)

_book_db: Rdict | None = None
_book_db_reader: Rdict | None = None

# Guards the actual book_db writes below (save_entry/add_parent_edge/
# propagate_book_status) against lost updates when two tasks run
# concurrently in the same worker process (e.g. --pool=threads) - a plain
# read-modify-write (read `existing`, merge, write back) can drop one side's
# change if two threads interleave it. Deliberately NOT guarding
# get_book_db()/get_book_db_reader()'s lazy open (a separate, accepted race)
# - this is scoped to writes only. RLock, not Lock: these functions call
# each other (and propagate_book_status recurses into itself) from the same
# thread, which a plain Lock would deadlock on.
_book_db_write_lock = threading.RLock()

# book_db has exactly one key namespace below (a plain hex Zobrist hash ->
# a position entry), plus "queue:jobs" (the queue registry, see
# register_queued_job) in a disjoint namespace that can never collide with a
# hash.
#
# Every entry is keyed by its position's CANONICAL hash, never by however it
# was actually reached on the real board: canonicalize() (api/zobrist.py) is
# called on the way into every function below that takes a `moves` argument,
# and the entry's own "moves" field stores that canonicalized form, not
# whatever orientation the caller happened to pass in. Two physically
# different (but board-symmetric) ways of reaching "the same" position
# always resolve to the one entry - there is no separate physical-hash layer
# and no per-entry "which symmetry" bookkeeping to translate between twins,
# because there is only ever one twin.
#
# The caller-facing orientation (whatever a human actually played on the
# real board) only matters at the API boundary - see api/routers/book.py,
# which canonicalizes an incoming request's moves once, translates every
# move-bearing field of the response back through the inverse symmetry
# before returning, and is the only layer that needs to know a `sym` value
# exists at all. Everything below this line works purely in canonical
# coordinates and never translates anything.
#
# One correctness rule this relies on throughout: a position's own canonical
# orientation is independent of its parent's. Appending one real move to an
# already-canonical prefix does not, in general, keep the result canonical -
# so every place that walks from a `moves` list to one of its children
# (add_parent_edge, delete_position_if_orphaned, compute_book_solved_status,
# compute_book_best_move, find_deepest_promising_leaf) re-canonicalizes at
# that step rather than just concatenating onto a prefix assumed already
# canonical. See canonicalize()'s own docstring.


def get_book_db() -> Rdict:
    """Lazily open the real book_db for read-write, not at import time.

    Only the process that owns writes (the Celery worker) should call this:
    RocksDB allows only one read-write handle on a given path at a time -
    a second process opening it this way raises an IO error ("lock hold by
    current process"). See get_book_db_reader() for the concurrent-safe
    counterpart the API process uses instead.
    """
    global _book_db
    if _book_db is None:
        _book_db = Rdict(settings.book_db_path)
    return _book_db


def get_book_db_reader() -> Rdict | None:
    """Lazily open book_db as a RocksDB "secondary" instance: unlike
    get_book_db(), this is safe to hold open in a different process from
    the one that owns the read-write handle (e.g. the API process reading
    while a separate Celery worker process writes). Calls
    try_catch_up_with_primary() on every use so reads reflect the writer's
    latest state rather than a stale snapshot from when this was first
    opened. Returns None if book_db doesn't exist yet (nothing written).
    """
    global _book_db_reader
    if _book_db_reader is None:
        try:
            _book_db_reader = Rdict(
                settings.book_db_path,
                access_type=AccessType.secondary(f"{settings.book_db_path}-secondary"),
            )
        except Exception:
            return None
    _book_db_reader.try_catch_up_with_primary()
    return _book_db_reader


def dedupe_symmetric_moves(parent_moves: list[str], top_moves: list[dict]) -> list[dict]:
    """Collapse board-symmetric duplicate candidates in `top_moves` down to
    one representative per symmetry class, keeping whichever has the most
    visits - the storage-side counterpart of api/routers/book.py's
    symmetric_to (which only flags a duplicate for display; this actually
    drops it before anything is ever persisted).

    The MCTS search has no symmetry awareness at all, so a position with a
    residual symmetry routinely explores several literal cells that are
    actually the same logical choice - confirmed empirically on the forced
    center opening, where four genuinely symmetric replies came back with
    bit-identical visits/avgValue/puct. That's not an independent second
    opinion worth combining (they're reads of the literal same subtree, not
    separate samples) - just redundant data, dropped outright rather than
    averaged. If two duplicates in the same group report different *solved*
    statuses, that's a genuine contradiction (the engine found conflicting
    proof about one position), logged rather than silently resolved -
    picking the higher-visits one is still the right fallback, just not a
    silent one.

    Preserves the relative order of whichever move survives each group.
    """
    best_by_child: dict[str, dict] = {}
    order: list[str] = []
    for move in top_moves:
        _, child_hash, _ = canonicalize(parent_moves + [move["move"]])
        existing = best_by_child.get(child_hash)
        if existing is None:
            best_by_child[child_hash] = move
            order.append(child_hash)
            continue

        existing_status = existing.get("status", "UNSOLVED")
        move_status = move.get("status", "UNSOLVED")
        if existing_status != "UNSOLVED" and move_status != "UNSOLVED" and existing_status != move_status:
            logger.warning(
                "Symmetric duplicates for %r disagree on solved status: %r=%s vs %r=%s",
                parent_moves, existing["move"], existing_status, move["move"], move_status,
            )

        if move.get("visits", 0) > existing.get("visits", 0):
            best_by_child[child_hash] = move

    return [best_by_child[h] for h in order]


def dedupe_symmetric_allowed_moves(parent_moves: list[str], allowed_moves: list[str]) -> list[str]:
    """The allowedMoves analogue of dedupe_symmetric_moves - collapses any
    board-symmetric duplicate labels (e.g. a human having approved both of a
    position's own two symmetric replies by hand, before the frontend drew
    ghosts covering a move's whole symmetry orbit) down to one, keeping
    whichever was listed first."""
    seen: dict[str, str] = {}
    order: list[str] = []
    for move in allowed_moves:
        _, child_hash, _ = canonicalize(parent_moves + [move])
        if child_hash not in seen:
            seen[child_hash] = move
            order.append(child_hash)
    return [seen[h] for h in order]


def save_entry(
    moves: list[str],
    job_status: str | None = None,
    result: dict | None = None,
    allowed_moves: list[str] | None = None,
    target_visits: int | None = None,
    used_nn: bool | None = None,
    db: Rdict | None = None,
) -> str:
    """Create or merge-update the book entry for the position reached by
    `moves`, keyed by its canonical hash (see canonicalize()). Only the
    book_db owner (the Celery worker) should call this without an explicit
    db - see get_book_db().

    `moves` is canonicalized here before anything else - the stored entry's
    own "moves" field is that canonical form, not necessarily the list
    passed in. Every other move-bearing argument (`result`, `allowed_moves`)
    must ALREADY be expressed in that same canonical frame by the caller
    (see api/routers/book.py, the one place real as-played moves get
    translated) - this function has no way to tell a canonical move label
    from a non-canonical one, so it never tries to translate either.

    job_status/result/allowed_moves/target_visits/used_nn left as None
    preserve whatever's already stored for that field (or a sensible
    default if there's no existing entry) rather than overwriting it - e.g.
    marking a job IN_PROGRESS doesn't erase a previous result, and vice
    versa. date_started is set once (first write for a given hash) and
    always preserved after that. Returns the canonical hash.
    """
    db = db if db is not None else get_book_db()
    with _book_db_write_lock:
        canonical_moves, hash_hex, _ = canonicalize(moves)

        existing = get_entry(hash_hex, db=db) or {}

        db[hash_hex] = json.dumps(
            {
                "moves": canonical_moves,
                "jobStatus": job_status if job_status is not None else existing.get("jobStatus", "IDLE"),
                "date_started": existing.get("date_started") or datetime.now(timezone.utc).isoformat(),
                "result": result if result is not None else existing.get("result"),
                "allowedMoves": allowed_moves if allowed_moves is not None else existing.get("allowedMoves"),
                # The iteration count this position's evaluation was actually
                # requested at (see api/tasks/book.py's SEARCH_LEVEL_ITERATIONS) -
                # not necessarily how many it actually ran, since a search can
                # finish early once it proves a result. Lets the frontend show
                # which level (Fast/Medium/Deep) a position was last searched
                # at, and offer re-running it deeper.
                "targetVisits": target_visits if target_visits is not None else existing.get("targetVisits"),
                # Whether that evaluation ran with the NN evaluator rather
                # than the heuristic one (see api/schemas/book.py's
                # SearchLevel.NN_* and BookEntry.usedNN) - needed alongside
                # targetVisits since an NN level and a heuristic level can
                # share the same iteration count (e.g. NN Deep and Very
                # Fast both run 200,000) and so aren't distinguishable by
                # targetVisits alone.
                "usedNN": used_nn if used_nn is not None else existing.get("usedNN", False),
                # Graph bookkeeping for solved-status/best-move propagation -
                # see propagate_book_status(). None of these four are settable
                # via save_entry itself: parentHashes only ever grows through
                # add_parent_edge(), and the other three are only ever
                # recomputed through compute_book_solved_status()/
                # compute_book_best_move(), never hand-set here, so a plain
                # save_entry() call (e.g. just bumping jobStatus) can't
                # accidentally clobber any of them with a stale value.
                "parentHashes": existing.get("parentHashes", []),
                "bookSolvedStatus": existing.get("bookSolvedStatus", "UNSOLVED"),
                "bookBestMove": existing.get("bookBestMove"),
                "bookBestValue": existing.get("bookBestValue"),
            }
        )
        return hash_hex


def add_parent_edge(child_moves: list[str], parent_hash: str, db: Rdict | None = None) -> str:
    """Record that `parent_hash` has the position reached by `child_moves` as
    a child - creating a bare entry for it first if it doesn't exist yet, so
    the edge isn't lost even if the child itself has never been evaluated.
    `child_moves` is whatever real move sequence reaches the child (not
    necessarily itself canonical - save_entry canonicalizes it). Idempotent
    (parent_hash is only added once). Returns the child's canonical hash."""
    db = db if db is not None else get_book_db()
    with _book_db_write_lock:
        child_hash = save_entry(child_moves, db=db)  # no-op merge-update if it already exists

        entry = get_entry(child_hash, db=db)
        parents = entry.get("parentHashes", [])
        if parent_hash not in parents:
            entry["parentHashes"] = [*parents, parent_hash]
            db[child_hash] = json.dumps(entry)
        return child_hash


def delete_position_if_orphaned(hash_hex: str, parent_hash: str, db: Rdict | None = None) -> None:
    """Drop `parent_hash` from hash_hex's parentHashes; if that leaves it
    with no parents at all, the position is genuinely unreachable now (not a
    transposition some other position still legitimately reaches it through
    - see add_parent_edge, the only thing that ever adds a parentHashes
    entry) - so delete it outright, recursing into its own candidate
    children first (same check, so a grandchild only dies if it too has no
    other parent left). A position with other parents remaining is just
    detached from this one, never deleted - its data may still be exactly
    what those other parents are relying on.

    No-op if hash_hex doesn't exist (e.g. a manually-added move that was
    never itself touched - there's nothing to delete)."""
    db = db if db is not None else get_book_db()
    with _book_db_write_lock:
        entry = get_entry(hash_hex, db=db)
        if entry is None:
            return

        remaining_parents = [p for p in entry.get("parentHashes", []) if p != parent_hash]
        if remaining_parents:
            entry["parentHashes"] = remaining_parents
            db[hash_hex] = json.dumps(entry)
            return

        for move in entry.get("allowedMoves") or []:
            _, child_hash, _ = canonicalize(entry["moves"] + [move])
            delete_position_if_orphaned(child_hash, parent_hash=hash_hex, db=db)

        del db[hash_hex]


def combine_child_statuses(child_statuses: list[str]) -> str:
    """Negamax over allowed children's solved statuses, in the same "last
    mover won" convention ParallelMCTS::backpropagate uses (see its comment:
    "SOLVED_WIN means the last mover won [...] a win from the parent's
    perspective") - a child WIN flips the parent to LOSS (the mover who
    reached it walked into a winning reply); a parent is only WIN once every
    child is LOSS (every reply is bad for whoever's replying); an unresolved
    child blocks any conclusion (returns UNSOLVED) even if a DRAW or LOSS is
    also present, since it might turn out to be the WIN that changes
    everything - only once every child is settled does a remaining DRAW
    resolve the parent to DRAW."""
    if not child_statuses:
        return "UNSOLVED"
    if any(s == "SOLVED_WIN" for s in child_statuses):
        return "SOLVED_LOSS"
    if any(s == "UNSOLVED" for s in child_statuses):
        return "UNSOLVED"
    if all(s == "SOLVED_LOSS" for s in child_statuses):
        return "SOLVED_WIN"
    return "SOLVED_DRAW"  # no WIN, nothing UNSOLVED, not all LOSS -> a settled mix of LOSS/DRAW


def compute_book_solved_status(entry: dict, db: Rdict) -> str:
    """A node's book-level solved status, in priority order:

    1. Its own engine result, if that search already proved something outright.
    2. Otherwise, whatever can be concluded by combining candidate children's
       freshest known statuses - each one's own independently-computed
       book-level status if it has one, else this search's own one-ply
       engine read on it (see _to_book_entry.child_status in
       api/routers/book.py, which already does the same fallback for
       display, and compute_book_best_move's own status_for). That fallback
       matters even when the child's own position has never been
       independently touched at all (still bare, or doesn't exist as its own
       entry yet) - this search can still have already proven that exact
       move as part of its own internal search (a real case: a search that
       ran long enough to fully solve several of its own replies without any
       of them ever being expanded as their own position), and skipping that
       would treat "never independently searched" as indistinguishable from
       "unproven" instead. This is what makes book-level status more
       powerful than result["solvedStatus"] alone - each child was evaluated
       in its own separate, bounded search with no way to know what any
       sibling's search found, so a forced sequence spanning several of them
       can go provable here even though no single search was deep enough to
       see it.

    Candidate children are allowedMoves directly when it's been set (an
    authoritative, human-curated list - NOT filtered against topMoves, since
    the whole point is to let someone force in a move the engine's own
    search didn't rank highly enough to include there) - falling back to
    every move in topMoves when it hasn't been.

    Always recomputed from the current allowed set and current children,
    never patched - see propagate_book_status().
    """
    result = entry.get("result")
    if result and result["solvedStatus"] != "UNSOLVED":
        return result["solvedStatus"]

    allowed = entry.get("allowedMoves")
    if allowed is not None:
        candidate_moves = allowed
    elif result:
        candidate_moves = [m["move"] for m in result["topMoves"]]
    else:
        candidate_moves = []

    engine_status_by_move = {m["move"]: m.get("status", "UNSOLVED") for m in result["topMoves"]} if result else {}

    child_statuses = []
    for move in candidate_moves:
        _, child_hash, _ = canonicalize(entry["moves"] + [move])
        child = get_entry(child_hash, db=db)
        book_status = child.get("bookSolvedStatus", "UNSOLVED") if child else "UNSOLVED"
        child_statuses.append(book_status if book_status != "UNSOLVED" else engine_status_by_move.get(move, "UNSOLVED"))

    return combine_child_statuses(child_statuses)


def _move_status(parent_moves: list[str], move: str, engine_moves: dict, db: Rdict) -> str:
    """Freshest known status (SOLVED_WIN/SOLVED_LOSS/UNSOLVED) for `move`
    played from `parent_moves`: the child's own book-level status if it's
    resolved, else the engine's frozen one-ply read on it from
    `engine_moves` (`entry["result"]["topMoves"]`, keyed by move) - a
    move's book-level status beats its stale engine snapshot, same
    preference order compute_book_best_move's own ranking uses. Shared by
    that ranking and find_deepest_promising_leaf's own use below.
    """
    _, child_hash, _ = canonicalize(parent_moves + [move])
    child = get_entry(child_hash, db=db)
    book_status = child.get("bookSolvedStatus", "UNSOLVED") if child else "UNSOLVED"
    if book_status != "UNSOLVED":
        return book_status
    engine_move = engine_moves.get(move)
    return engine_move.get("status", "UNSOLVED") if engine_move else "UNSOLVED"


def compute_book_best_move(entry: dict, db: Rdict) -> tuple[str | None, float | None]:
    """The best currently-allowed move for this position, and its value - the
    latter in the same perspective as result["rootAvgValue"] (whoever just
    moved *into* this position, not whoever's about to move here - see this
    function's ranking logic below for the perspective actually used to
    compare candidates, which is the opposite of this) - or (None, None) if
    there's no result yet, or no candidate moves at all.

    Unlike result["bestMove"]/["rootAvgValue"] (the engine's own one-shot
    snapshot from this position's own last search, which never updates when
    something *else* changes - see propagate_book_status), this is always
    recomputed fresh from the current allowed set and each candidate's
    freshest known status/value, the same way compute_book_solved_status is:
    a move's own book-level status beats the engine's stale one-ply read on
    it.

    Ranks by: a proven win beats everything; among the rest, not-a-proven-
    loss beats a proven loss; ties broken by the deepest known value for that
    move - a child's own best reply if it has one (one ply deeper, and so
    flipped back to this position's own perspective - see
    docs/js/book.js's childValueForViewer for why), else this move's own
    avgValue from the engine's one-ply read (already in this position's own
    perspective - no flip) - the exact same ranking
    docs/js/book.js's compareByValue already uses to sort the table, so
    "best" here always agrees with whatever sorts first there.
    """
    result = entry.get("result")
    if not result:
        return None, None

    allowed = entry.get("allowedMoves")
    candidate_moves = allowed if allowed is not None else [m["move"] for m in result["topMoves"]]
    if not candidate_moves:
        return None, None

    engine_moves = {m["move"]: m for m in result["topMoves"]}

    def status_for(move: str) -> str:
        return _move_status(entry["moves"], move, engine_moves, db)

    def value_for(move: str) -> float | None:
        _, child_hash, _ = canonicalize(entry["moves"] + [move])
        child = get_entry(child_hash, db=db)
        if child is not None and child.get("bookBestMove") is not None:
            # The child's own live best value (see this function's own
            # return statement below) is already in the perspective of
            # whoever moved *into* the child - this position's own mover,
            # exactly what's needed here - and, being recursive, it's
            # already informed by whatever's deepest at the child's own
            # children too, not just one ply down. No flip, no re-deriving
            # it from a frozen topMoves snapshot.
            return child.get("bookBestValue")

        # bookBestMove not computed yet for this child (predates the field,
        # or hasn't been touched by set_allowed_moves/evaluate_position
        # since) - fall back to a plain one-ply read of its frozen
        # result["bestMove"] snapshot instead. .get(...), not indexing: a
        # topMoves entry isn't guaranteed to carry every field (e.g. a
        # hand-built test fixture) - treat a missing one as "nothing known"
        # rather than raising.
        child_result = child.get("result") if child else None
        child_best_move = child_result.get("bestMove") if child_result else None
        if child_best_move:
            child_top_move = next(
                (tm for tm in child_result.get("topMoves", []) if tm.get("move") == child_best_move), None
            )
            if child_top_move is not None and "avgValue" in child_top_move:
                return -child_top_move["avgValue"]
        engine_move = engine_moves.get(move)
        return engine_move.get("avgValue") if engine_move else None

    def rank_key(move: str) -> tuple:
        status = status_for(move)
        status_rank = 0 if status == "SOLVED_WIN" else (2 if status == "SOLVED_LOSS" else 1)
        value = value_for(move)
        # A move with no numeric read at all sorts after one that has a
        # known value, better or worse - same convention as
        # docs/js/book.js's compareByValue.
        return (status_rank, 0 if value is not None else 1, -(value or 0.0))

    best_move = min(candidate_moves, key=rank_key)
    best_value = value_for(best_move)
    # Flipped before returning: value_for (like rank_key/childValueForViewer)
    # works in the perspective of whoever's choosing among these moves, to
    # rank them correctly against each other - but bestValue itself has to
    # match result["rootAvgValue"]'s own established convention (the
    # perspective of whoever just moved *into* this position, not whoever's
    # about to move here - see docs/js/book.js's childValueForViewer for how
    # that convention was confirmed), since api/routers/book.py falls back
    # to that raw value verbatim for an entry this hasn't been computed for
    # yet - the two must agree, or the same field would mean opposite things
    # depending on whether propagate_book_status happened to already run.
    return best_move, (None if best_value is None else -best_value)


def can_deepen_entry(entry: dict, target_visits: int | None, use_nn: bool) -> bool:
    """Would (re-)running a search at `target_visits`/`use_nn` actually
    improve on what `entry` already has, rather than just repeating it?

    Raw visit counts are only comparable within the same evaluator - an NN
    level deliberately runs far fewer iterations than a heuristic one for
    the same (or better) search quality (see SEARCH_LEVEL_ITERATIONS), so
    one more NN visit isn't "more" than a heuristic one, or vice versa.
    That makes this: an upgrade from the heuristic evaluator to the NN one
    always counts as deepening, regardless of either side's visit count;
    going the other way (NN requested, entry already heuristic) never does,
    since a heuristic re-search isn't an improvement over an existing NN
    read; and with the evaluator unchanged, it's strictly more visits than
    the entry already has. `target_visits=None` (the caller's own "use
    whatever DEEP defaults to" case) never counts as deepening anything -
    there's no concrete number to compare against.
    """
    if target_visits is None:
        return False
    entry_used_nn = entry.get("usedNN", False)
    if use_nn != entry_used_nn:
        return use_nn  # upgrading to NN deepens; downgrading away from it doesn't
    return target_visits > (entry.get("targetVisits") or 0)


def _unvisited_candidate(entry: dict, db: Rdict) -> str | None:
    """A candidate move of `entry` (allowedMoves if set, else its topMoves -
    same fallback compute_book_best_move/compute_book_solved_status use)
    that's never actually had a search run on it: no entry at all, or a
    bare add_parent_edge stub with no result - or None if every candidate
    has at least one. Returns the first such move found, in candidate-list
    order; there's no ranking among them since, by definition, none of them
    has a value to rank by.

    This is exactly the set of moves compute_book_best_move's rank_key will
    never select (a missing value always sorts after a known one, win or
    lose) - which matters because a human-curated allowedMoves entry isn't
    filtered against topMoves (see compute_book_solved_status's docstring):
    someone can force in a move the engine's own search never ranked highly
    enough to report, and that move then sits with no entry/result of its
    own at all. compute_book_solved_status's combine_child_statuses treats
    any UNSOLVED child as blocking proof outright, so a never-searched
    candidate like this permanently blocks its parent from ever resolving -
    it has to get a real search eventually, even though it'll never win
    compute_book_best_move's own ranking on its way to getting one. See
    find_deepest_promising_leaf's use of this.
    """
    result = entry.get("result")
    allowed = entry.get("allowedMoves")
    candidate_moves = allowed if allowed is not None else ([m["move"] for m in result["topMoves"]] if result else [])
    for move in candidate_moves:
        _, child_hash, _ = canonicalize(entry["moves"] + [move])
        child = get_entry(child_hash, db=db)
        if child is None or child.get("result") is None:
            return move
    return None


def _next_leaf_step(
    canonical_moves: list[str], entry: dict, db: Rdict, target_visits: int | None, use_nn: bool
) -> str | None:
    """The single move find_deepest_promising_leaf's walk should step into
    next, from a position it's already decided to walk past (a real result,
    not itself deepenable) - the current best-known move, unless it's a
    proven SOLVED_LOSS, in which case a neglected _unvisited_candidate
    instead - see find_deepest_promising_leaf's own docstring for why. None
    if compute_book_best_move found no candidates at all. Pulled out on its
    own so find_deepest_promising_leaf_display's caller-frame walk can share
    this exact decision rather than drift from it.
    """
    best_move, _ = compute_book_best_move(entry, db=db)
    if best_move is None:
        return None

    if target_visits is not None:
        engine_moves = {m["move"]: m for m in (entry.get("result") or {}).get("topMoves", [])}
        if _move_status(canonical_moves, best_move, engine_moves, db) == "SOLVED_LOSS":
            fallback_move = _unvisited_candidate(entry, db=db)
            if fallback_move is not None:
                return fallback_move

    return best_move


def find_deepest_promising_leaf(
    moves: list[str], db: Rdict, target_visits: int | None = None, use_nn: bool = False
) -> list[str]:
    """Walk down from `moves`, repeatedly stepping into the current
    best-known move at each position (compute_book_best_move's own ranking -
    status first, then value), until reaching either:

    - a position that's never actually had a real search run on it: no
      entry at all, or an entry with no result yet (e.g. a bare stub
      created by add_parent_edge for a move that's only ever been proven as
      part of some ancestor's own one-ply engine read - see
      compute_book_solved_status's docstring on why that's enough to
      resolve a status without the move ever being independently
      searched); or
    - a position closer to `moves` whose existing result the *current*
      selection (`target_visits`/`use_nn`) would actually deepen - see
      can_deepen_entry. Checked at every step on the way down, so the
      shallowest deepenable position wins rather than the deepest: once the
      NN evaluator exists, redoing a shallow, heuristic-only node with the
      NN (or just more visits) is worth more than pushing the frontier one
      more ply deeper on a line that's already using the best search this
      call has to offer.

    Either way, that position is the real next thing worth running a real
    search on. Returns `moves`' own canonical form unchanged if it already
    qualifies on either count.

    One exception to "repeatedly stepping into the current best-known
    move": only when `target_visits` is given (a real "Depth Solve" click,
    never the frontier-only default) and the best-known move is itself a
    proven SOLVED_LOSS (see _move_status) - which, since compute_book_best_move's
    own ranking already prefers any non-loss candidate over a losing one,
    only happens once every candidate here loses - this checks the current
    position for an _unvisited_candidate (typically a manually added
    allowedMove the engine's own search never ranked, so it never wins
    compute_book_best_move's own comparison) and steps into that instead.
    Without this, such a move would sit forever: every step here always
    prefers the best-known move over an unvisited one, so a sibling that
    can never BE the best-known move - lacking any value to rank by - would
    never get walked into no matter how many times this runs, even though
    it permanently blocks its parent's own proof (see _unvisited_candidate's
    docstring). This still gives the best-known line full priority: an
    otherwise-promising (UNSOLVED) best move is always pushed deeper,
    however many times its own current ply has already been searched - an
    unvisited sibling is only ever picked up once that line is a proven
    loss, i.e. last, not first.

    Re-canonicalizes at every step (see canonicalize()'s docstring on why a
    canonical prefix plus one more real move isn't itself guaranteed
    canonical) rather than just concatenating to a running list.

    Used by api/tasks/book.py's depth_search to find a job's actual target
    without the caller (or the UI) needing to know the book's current shape
    at all - just "go expand (or improve) the next most promising thing past
    here". A nice side effect: landing on a proven-but-never-independently-
    searched stub like this is exactly how such a stub gets turned into real
    data, the same self-healing path propagate_book_status's own callers
    already rely on elsewhere.

    `seen` guards against a cycle that should be structurally impossible -
    propagate_book_status's own docstring notes capture counts are baked
    into the hash and never decrease, so the position graph is provably
    acyclic - cheap insurance, not a real expected case.
    """
    current_moves = moves
    seen: set[str] = set()
    while True:
        canonical_moves, hash_hex, _ = canonicalize(current_moves)
        if hash_hex in seen:
            return canonical_moves
        seen.add(hash_hex)

        entry = get_entry(hash_hex, db=db)
        if entry is None or entry.get("result") is None:
            return canonical_moves

        if can_deepen_entry(entry, target_visits=target_visits, use_nn=use_nn):
            return canonical_moves

        next_move = _next_leaf_step(canonical_moves, entry, db, target_visits, use_nn)
        if next_move is None:
            return canonical_moves

        current_moves = canonical_moves + [next_move]


def find_deepest_promising_leaf_display(
    moves: list[str], db: Rdict, target_visits: int | None = None, use_nn: bool = False
) -> list[str]:
    """Same walk as find_deepest_promising_leaf, in the caller's own
    as-played orientation throughout, instead of the canonical one -
    translating each chosen step back through its own symmetry (see
    api/zobrist's apply_symmetry) before appending it, so the result is a
    real, replayable move sequence starting from `moves` exactly as given.
    Re-canonicalizes (and so, potentially, re-translates relative to the
    frame actually displayed so far) at every step, for the same reason
    find_deepest_promising_leaf itself does - see its own docstring.

    For a caller that wants to actually show or jump to the resulting
    position (the book UI's own "jump to the Depth Solve target" button) -
    not identify a job's dispatch target in canonical form, which
    find_deepest_promising_leaf itself already does and depth_search
    already uses. Read-only, like that one: finds the position, doesn't
    search or save anything at it.
    """
    display_moves = list(moves)
    seen: set[str] = set()
    while True:
        canonical_moves, hash_hex, sym = canonicalize(display_moves)
        if hash_hex in seen:
            return display_moves
        seen.add(hash_hex)

        entry = get_entry(hash_hex, db=db)
        if entry is None or entry.get("result") is None:
            return display_moves

        if can_deepen_entry(entry, target_visits=target_visits, use_nn=use_nn):
            return display_moves

        next_move = _next_leaf_step(canonical_moves, entry, db, target_visits, use_nn)
        if next_move is None:
            return display_moves

        display_moves = display_moves + [apply_symmetry(next_move, sym, inverse=True)]


def propagate_book_status(hash_hex: str, db: Rdict | None = None) -> None:
    """Recompute hash_hex's bookSolvedStatus and bookBestMove/bookBestValue
    and, only if any of them actually changed, recurse into every recorded
    parent (see add_parent_edge) to do the same - a change (a newly proved
    status, one reverted back to UNSOLVED because a new unresolved child was
    added to allowedMoves, a move removed that was the best one, or a
    child's own deeper search revealing a better value) can flip an
    ancestor's own conclusion, however far up the DAG. Stops the instant a
    level doesn't change, or there are no more parents. No cycle risk:
    capture counts (baked into the hash) never decrease and every move adds
    exactly one stone, so the position graph is provably acyclic - this
    can't loop forever.
    """
    db = db if db is not None else get_book_db()
    with _book_db_write_lock:
        entry = get_entry(hash_hex, db=db)
        if entry is None:
            return

        new_status = compute_book_solved_status(entry, db=db)
        new_best_move, new_best_value = compute_book_best_move(entry, db=db)
        changed = (
            new_status != entry["bookSolvedStatus"]
            or new_best_move != entry.get("bookBestMove")
            or new_best_value != entry.get("bookBestValue")
        )
        if not changed:
            return

        entry["bookSolvedStatus"] = new_status
        entry["bookBestMove"] = new_best_move
        entry["bookBestValue"] = new_best_value
        db[hash_hex] = json.dumps(entry)

        for parent_hash in entry.get("parentHashes", []):
            propagate_book_status(parent_hash, db=db)


def get_entry(hash_hex: str, db: Rdict | None = None) -> dict | None:
    """Look up the book entry stored for `hash_hex`, or None if nothing is
    stored for it. Defaults to the read-only secondary handle
    (get_book_db_reader), safe to call from the API process even while a
    separate worker process holds book_db open for writes.
    """
    db = db if db is not None else get_book_db_reader()
    if db is None:
        return None
    raw = db.get(hash_hex)
    return json.loads(raw) if raw is not None else None


# Single key holding the whole evaluate_position queue registry (see
# register_queued_job) - "queue:" is a disjoint namespace from position
# hashes (fixed-length hex Zobrist hashes - see canonicalize()), so the two
# can never collide.
_QUEUE_REGISTRY_KEY = "queue:jobs"


def register_queued_job(
    job_id: str,
    moves: list[str],
    target_visits: int,
    db: Rdict | None = None,
    job_type: str = "EVALUATE",
    used_nn: bool = False,
) -> None:
    """Record an evaluate_position (or depth_search) call as pending, from
    the moment it's dispatched - before it even acquires api/tasks/book.py's
    _search_semaphore, so a job still waiting its turn shows up here just
    like one actually running - until unregister_queued_job removes it.
    `job_id` just needs to be unique per call (evaluate_position generates
    its own, independent of Celery's own task id, so this works whether the
    call came through Celery or - as in tests - directly).

    `moves` is recorded as given (whatever orientation dispatched the job),
    for the queue panel's own display - not re-canonicalized, since this
    registry isn't book_db's position-keyed data and nothing here needs to
    look it up by hash.

    `job_type` is "EVALUATE" (the default) or "DEPTH_SEARCH" - for the
    latter, `moves` is the position the job was launched *from*, not the one
    it'll actually end up searching (that's only resolved once the job's own
    turn at _search_semaphore comes up - see depth_search), so the frontend
    needs to know which kind of entry this is to label it correctly (see
    QueuedJob.jobType).

    Lets the API report a live list of what's queued/running and how deep
    each one is set to search (see GET /pente/book/queue) without touching
    Celery's own broker at all - the queue's real state already lives here,
    in the one place (book_db) the API otherwise reads everything from.
    """
    db = db if db is not None else get_book_db()
    with _book_db_write_lock:
        registry = _load_queue_registry(db)
        registry[job_id] = {
            "moves": moves,
            "targetVisits": target_visits,
            "queuedAt": datetime.now(timezone.utc).isoformat(),
            "jobType": job_type,
            "usedNN": used_nn,
        }
        db[_QUEUE_REGISTRY_KEY] = json.dumps(registry)


def unregister_queued_job(job_id: str, db: Rdict | None = None) -> None:
    """Remove a job recorded by register_queued_job, once it's finished -
    successfully or not (see evaluate_position's outer finally)."""
    db = db if db is not None else get_book_db()
    with _book_db_write_lock:
        registry = _load_queue_registry(db)
        if registry.pop(job_id, None) is not None:
            db[_QUEUE_REGISTRY_KEY] = json.dumps(registry)


def get_queued_jobs(db: Rdict | None = None) -> list[dict]:
    """Every job currently recorded as pending (see register_queued_job),
    oldest first. Defaults to the read-only secondary handle, like get_entry."""
    db = db if db is not None else get_book_db_reader()
    if db is None:
        return []
    return sorted(_load_queue_registry(db).values(), key=lambda job: job["queuedAt"])


def reset_queued_jobs(db: Rdict | None = None) -> None:
    """Clears the queue registry outright - called once when the worker
    process starts (see the worker_ready signal handler in
    api/tasks/book.py), since nothing recorded as in-flight at that moment
    actually survived whatever just (re)started the process."""
    db = db if db is not None else get_book_db()
    with _book_db_write_lock:
        db[_QUEUE_REGISTRY_KEY] = json.dumps({})


def reset_stale_job_statuses(db: Rdict | None = None) -> list[list[str]]:
    """Flips every position entry still recorded as QUEUED or IN_PROGRESS
    back to FAILED - called once when the worker process starts, right
    alongside reset_queued_jobs (see the worker_ready signal handler in
    api/tasks/book.py), for the same reason: a job's QUEUED/IN_PROGRESS
    jobStatus only ever gets written by evaluate_position/depth_search as
    part of that one dispatch (see _search_and_save), and only ever moves on
    from there once that same dispatch finishes - so anything still showing
    QUEUED/IN_PROGRESS at startup belongs to a dispatch that got dropped
    along with whatever process just (re)started (the worker stopped mid-
    job, or the whole stack came down and back up) and will never finish it
    itself. Without this, that position's jobStatus just sits there forever
    - nothing else ever revisits it - showing as perpetually
    queued/running in the UI with no way to act on it.

    Reset to FAILED rather than IDLE: this *was* a real search that didn't
    complete, the same situation _search_and_save's own except clause
    already treats as FAILED for any other kind of failure - which also
    means it gets the UI treatment FAILED already has (whatever
    result/visit count the position still has from before, plus a
    Queue/Deepen/Re-run button to send it back through) rather than a dead
    end.

    Returns each reset entry's own "moves" (its real, as-stored move
    sequence - not necessarily canonical, see save_entry's docstring),
    oldest-queued position first is NOT guaranteed (book_db iteration order
    isn't meaningful here) - just every one that was touched, so the
    caller (the worker_ready handler) can log a direct link to each
    alongside the summary count, not just how many. Collects the stale
    entries into a list before writing any of them back, rather than
    mutating book_db mid-iteration over it.
    """
    db = db if db is not None else get_book_db()
    with _book_db_write_lock:
        stale = []
        for key, raw in db.items():
            if key == _QUEUE_REGISTRY_KEY:
                continue
            entry = json.loads(raw)
            if entry.get("jobStatus") in ("QUEUED", "IN_PROGRESS"):
                stale.append((key, entry))

        for key, entry in stale:
            entry["jobStatus"] = "FAILED"
            db[key] = json.dumps(entry)

        return [entry["moves"] for _, entry in stale]


def _load_queue_registry(db: Rdict) -> dict:
    raw = db.get(_QUEUE_REGISTRY_KEY)
    return json.loads(raw) if raw is not None else {}
