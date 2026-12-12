from datetime import datetime
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

# Column A-T skipping I (matches GameUtils::parseMove's "skip I" convention),
# row 1-19 (19x19 board - the only size the API ever computes hashes for).
# Rejects a malformed label like "P0" or "I5" here, at the request-validation
# layer, before it ever reaches compute_hash: PenteGame::makeMove/parseMove
# don't validate their input and segfault on some malformed labels (e.g. a
# row of "0") rather than raising - see api/tests/test_propagation.py's
# module docstring. A validly-formatted but illegal move (e.g. an
# already-occupied cell) still isn't caught here - that's still handled by
# the ValueError -> 400 already in place around compute_hash calls.
MoveStr = Annotated[str, StringConstraints(pattern=r"^[A-HJ-T](?:[1-9]|1[0-9])$")]


class JobStatus(str, Enum):
    IDLE = "IDLE"
    QUEUED = "QUEUED"
    IN_PROGRESS = "IN_PROGRESS"
    FAILED = "FAILED"


class SearchLevel(str, Enum):
    # How hard to search a position - the only lever exposed for that now;
    # each maps to a hardcoded iteration count (see
    # api/tasks/book.py's SEARCH_LEVEL_ITERATIONS).
    VERY_FAST = "VERY_FAST"
    FAST = "FAST"
    MEDIUM = "MEDIUM"
    DEEP = "DEEP"
    MAX = "MAX"
    # NN_* levels run the engine's NN evaluator (-N) instead of the hand-
    # crafted heuristic, with a root-visit floor (-v, see
    # api/engine.py's run_search) forcing every legal move to get a fair
    # look before PUCT narrows in - so these are stronger results despite
    # far lower iteration counts than their heuristic counterparts (see
    # api/tasks/book.py's SEARCH_LEVEL_ITERATIONS/SEARCH_LEVEL_USE_NN).
    NN_VERY_FAST = "NN_VERY_FAST"
    NN_FAST = "NN_FAST"
    NN_MEDIUM = "NN_MEDIUM"
    NN_DEEP = "NN_DEEP"
    # PNS proof-number-search levels (see api/tasks/book.py's solve_position/
    # SOLVE_LEVEL_SECONDS) - fundamentally different from every level above:
    # a time-boxed attempt to PROVE this exact position's game-theoretic
    # result, not an MCTS iteration count. These have no entries in
    # SEARCH_LEVEL_ITERATIONS/SEARCH_LEVEL_USE_NN/SEARCH_LEVEL_MIN_ROOT_VISITS/
    # SEARCH_LEVEL_SECONDS - every call site that indexes those by a
    # caller-supplied level must check api/tasks/book.py's is_solve_level
    # first, same as this one does for its own SOLVE_LEVEL_SECONDS.
    SOLVE_2S = "SOLVE_2S"
    SOLVE_10S = "SOLVE_10S"
    SOLVE_30S = "SOLVE_30S"


class SolvedStatus(str, Enum):
    # Matches ParallelMCTS::solvedStatusName's actual JSON strings exactly
    # (see ParallelMCTS::toJSON) - the engine never emits bare "WIN"/"LOSS"/
    # "DRAW", only these. Getting this wrong isn't a cosmetic mismatch: it's
    # a Pydantic ValidationError (500) the instant a real solved position's
    # own result or a topMove's status reaches this schema.
    UNSOLVED = "UNSOLVED"
    SOLVED_WIN = "SOLVED_WIN"
    SOLVED_LOSS = "SOLVED_LOSS"
    SOLVED_DRAW = "SOLVED_DRAW"


ExpandedState = Literal["false", "true", "in progress"]


class TopMove(BaseModel):
    move: str
    visits: int
    prior: float
    avgValue: float | None  # null only for a manually-added move with no engine data yet - see _to_book_entry
    puct: float | None  # null once a move is solved - see ParallelMCTS::toJSON
    status: SolvedStatus
    isAllowed: bool
    expanded: ExpandedState
    # Set when an earlier move in this same topMoves list leads to a
    # board-symmetric twin of this move's own child position (see
    # kv_store.compute_canonical_hash) - i.e. two "different" candidates that
    # are actually the same choice mirrored. Points at that earlier move;
    # None if this is the first (or only) move seen for its symmetry class.
    symmetricTo: str | None = None
    # How many moves are already in the allowed-move list for the position
    # this move leads to - a quick sense, from the parent's own table, of how
    # much book already exists past this move without having to drill in.
    # 0 if the child has never been touched at all.
    childMoveCount: int = 0
    # The targetVisits the child's own last evaluation was run at (see
    # BookEntry.targetVisits) - None if it's never been evaluated at all.
    # Lets the table show each child's own search level (Fast/Medium/Deep)
    # and offer re-running one deeper without having to drill into it first.
    childTargetVisits: int | None = None
    # Whether `move`'s own child position currently has a real search job
    # running - independent of `expanded` above, which deliberately keeps
    # reporting "true" off a still-good older result while a same-level
    # re-run (or a deepen) is in flight rather than masking it with "in
    # progress" (see _to_book_entry.expanded_state's docstring). Lets the
    # frontend still know a just-requested re-run has actually been picked
    # up by the worker, so it can stop assuming so locally - see
    # docs/js/book.js's deepeningMoves.
    childInProgress: bool = False
    # The avgValue the engine found for `move`'s own child's best reply - one
    # ply deeper than avgValue itself. Every node's own value is recorded
    # for whoever just moved to reach it (confirmed empirically - see
    # docs/js/book.js's childValueForViewer), so this one is in the
    # opponent's perspective (they're the one who'd play that reply), unlike
    # avgValue, which is already in this position's own to-move player's
    # perspective - the frontend flips this one, not avgValue, before
    # displaying either. None if the child's own search hasn't run yet, or
    # found no legal replies at all.
    childBestMoveValue: float | None = None
    # The actual number of visits the child's own last search achieved (see
    # BookEntry.totalVisits) - not necessarily the same as childTargetVisits,
    # since a search can finish early (a proven result) or late (cut short by
    # childArenaExhausted below) rather than exactly hitting its target.
    # None if the child has never been evaluated at all.
    childTotalVisits: int | None = None
    # Whether the child's own last search actually ran out of tree-arena
    # memory before finishing (see BookEntry.arenaExhausted) - None if it's
    # never been evaluated. The requested childTargetVisits alone can't tell
    # this apart from "reached its target with room to spare": DEEP/MAX are
    # both requested identically regardless of which machine runs them, but
    # whether one actually ran out of RAM is a fact about that specific run -
    # the signal worth checking before assuming a same-level DEEP/MAX re-run
    # (see docs/js/book.js's rerunLabel) has nothing new to find, especially
    # if book_db is ever moved to a machine with more RAM than this one.
    childArenaExhausted: bool | None = None
    # Whether `move`'s own child's last evaluation ran with the NN evaluator
    # (see BookEntry.usedNN) - None if it's never been evaluated. Needed
    # alongside childTargetVisits to tell apart an NN run from a heuristic
    # run that happens to share the same iteration count (e.g. NN Deep and
    # Very Fast both run 200,000 iterations) - see
    # api/tasks/book.py's SEARCH_LEVEL_USE_NN.
    childUsedNN: bool | None = None


class BookEntry(BaseModel):
    # Echoed back so the caller always has the exact move sequence this
    # entry represents, regardless of whether a search has completed yet -
    # e.g. to queue a follow-up move (POST moves + [nextMove]) right after
    # clicking into a still-QUEUED/IN_PROGRESS position, without having to
    # independently track the move history client-side.
    moves: list[str]
    jobStatus: JobStatus
    totalVisits: int
    solvedStatus: SolvedStatus
    bestValue: float
    bestMove: str | None  # null: no completed search yet (freshly queued, or root has no children)
    date_started: datetime
    topMoves: list[TopMove]
    # The targetVisits this position's own last evaluation was run at - None
    # if it's never been evaluated (still QUEUED/IN_PROGRESS with no prior
    # result, or a bare stub). See TopMove.childTargetVisits for the same
    # thing one ply down, per candidate move.
    targetVisits: int | None = None
    # Whether this position's own last search actually ran out of tree-arena
    # memory before finishing - None if it's never been evaluated. See
    # TopMove.childArenaExhausted for why this (not targetVisits) is the
    # thing worth checking before assuming a same-level re-run has nothing
    # new to find.
    arenaExhausted: bool | None = None
    # Whether this position's own last search ran with the NN evaluator
    # rather than the heuristic one - see SearchLevel's NN_* members and
    # api/tasks/book.py's SEARCH_LEVEL_USE_NN. False (not None) for a
    # position that's never been evaluated, or predates this field -
    # "never run with NN" is the correct read either way.
    usedNN: bool = False


class QueuedJob(BaseModel):
    # A single evaluate_position (or depth_search) call dispatched but not
    # yet finished - including the one actually running right now, since
    # there's no reliable way to tell which registry entry that is (see
    # kv_store.register_queued_job) - the frontend's ETA math treats the
    # oldest one as "running now" instead.
    moves: list[str]
    targetVisits: int
    queuedAt: datetime
    # Rough wall-clock estimate for how long this job itself takes once it
    # starts - None for DEEP (arena-bound, not time-bound - see
    # api/tasks/book.py's SEARCH_LEVEL_SECONDS). The frontend chains these
    # together, in order, into each job's own estimated start/end and an
    # overall "queue empty at" time.
    estimatedSeconds: int | None = None
    # "EVALUATE" (the default): `moves` is exactly what's being searched.
    # "DEPTH_SEARCH": `moves` is only the position the job was launched
    # *from* - the worker itself finds and searches the deepest, most-
    # promising not-yet-searched position reachable from there (see
    # api/tasks/book.py's depth_search), which isn't known until the job's
    # own turn to search actually comes up. "SOLVE": a PNS proof-search
    # (api/tasks/book.py's solve_position) rather than an MCTS one -
    # `moves` is still exactly what's being searched, like EVALUATE, but
    # `targetVisits` below means seconds, not an iteration count (see
    # solve_position's own register_queued_job call). Lets the frontend
    # label these differently in the queue panel instead of implying
    # `moves` itself is what's about to be searched, or that targetVisits
    # means the same thing for every job type.
    jobType: Literal["EVALUATE", "DEPTH_SEARCH", "SOLVE"] = "EVALUATE"
    # Whether this job will run with the NN evaluator - see BookEntry.usedNN.
    usedNN: bool = False


class QueueResponse(BaseModel):
    count: int
    jobs: list[QueuedJob]


class DepthSearchTargetResponse(BaseModel):
    # The real, replayable move sequence (same orientation as the request's
    # own `moves`) that a Depth Solve dispatched right now, at `level`,
    # would actually land on - see kv_store.find_deepest_promising_leaf_display.
    moves: list[MoveStr]


class EvaluateRequest(BaseModel):
    moves: list[MoveStr]
    level: SearchLevel = SearchLevel.MEDIUM
    # A digit string ("5", "12", ...) or the literal "all" - see
    # api/tasks/book.py's parse_expand_limit for what this actually
    # becomes (an int, or None for "all") and DEFAULT_EXPAND_LIMIT for why
    # "5" is the default here too. A plain str, not an int|None, so the
    # router can validate it with the exact same parse_expand_limit GET's
    # own query param uses, rather than two different representations of
    # the same setting needing two different validations.
    expandLimit: str = "5"


class EvaluateResponse(BaseModel):
    job_id: str
    jobStatus: JobStatus


class AllowedMovesRequest(BaseModel):
    moves: list[MoveStr]
    allowedMoves: list[MoveStr]


class UpdatedMove(BaseModel):
    move: str
    isAllowed: bool


class AllowedMovesResponse(BaseModel):
    solvedStatus: SolvedStatus
    updatedMoves: list[UpdatedMove]
