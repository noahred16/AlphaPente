"""Tests for solved-status propagation up the parent DAG (see
kv_store.combine_child_statuses / propagate_book_status). Uses a temporary
RocksDB (pytest's tmp_path) so this never touches the real book_db, and
fabricated result dicts (no real engine search) since propagation only cares
about solvedStatus/topMoves, not how a position was actually reached.

Move labels below still have to be real, legal Pente coordinates, even
though the results themselves are fabricated - compute_hash always replays
them through the real engine (that's the whole point of it), and an
invalid-format label crashes it rather than raising cleanly (a real gap in
PenteGame::makeMove/parseMove, worth hardening separately - a
validly-formatted-but-illegal move like a repeated cell does raise
ValueError correctly, see test_zobrist.py).

Every entry below is keyed by its CANONICAL hash (see api/kv_store.py's
module docstring), not the literal moves list handed to save_entry/
add_parent_edge - and a canonical prefix plus one more real move isn't
itself guaranteed canonical (canonicalize()'s docstring), so a test that
hand-builds several levels of the same line can't just concatenate its own
literal move labels the way the pre-canonical-storage version of this suite
did. _descend() below re-canonicalizes at each step exactly the way
kv_store itself does, so a multi-level fixture's child/grandchild entries
land at the same keys compute_book_best_move/find_deepest_promising_leaf
will actually look them up at."""
import pytest
from rocksdict import Rdict

kv_store = pytest.importorskip("api.kv_store", reason="pente_native not built; see README for build steps")


@pytest.fixture
def db(tmp_path):
    rdict = Rdict(str(tmp_path / "test_book.db"))
    yield rdict
    rdict.close()


def _descend(start_moves, *child_moves):
    """The real, canonical-at-every-step move list reached by starting at
    start_moves and appending child_moves one at a time, re-canonicalizing
    before each append - mirrors find_deepest_promising_leaf's own loop.
    Returns the final position's own canonical form - what save_entry would
    store as its "moves", and what a move chain ending there needs to equal
    for a lookup keyed off an ancestor's topMoves to land on it."""
    moves = start_moves
    for move in child_moves:
        canonical_moves, _, _ = kv_store.canonicalize(moves)
        moves = canonical_moves + [move]
    canonical_moves, _, _ = kv_store.canonicalize(moves)
    return canonical_moves


# ─── combine_child_statuses: pure negamax, no book_db involved ───────────────


@pytest.mark.parametrize(
    "child_statuses,expected",
    [
        ([], "UNSOLVED"),
        (["SOLVED_WIN"], "SOLVED_LOSS"),
        (["SOLVED_LOSS", "SOLVED_WIN", "UNSOLVED"], "SOLVED_LOSS"),  # one WIN is enough, regardless of the rest
        (["SOLVED_LOSS", "SOLVED_LOSS"], "SOLVED_WIN"),  # every reply bad for the opponent
        (["SOLVED_LOSS", "UNSOLVED"], "UNSOLVED"),  # unresolved blocks a conclusion even with no WIN
        (["SOLVED_LOSS", "SOLVED_DRAW"], "SOLVED_DRAW"),  # settled mix of LOSS/DRAW, no WIN, nothing pending
    ],
)
def test_combine_child_statuses(child_statuses, expected):
    assert kv_store.combine_child_statuses(child_statuses) == expected


# ─── add_parent_edge ──────────────────────────────────────────────────────────


def test_add_parent_edge_creates_bare_child_and_records_parent(db):
    child_hash = kv_store.add_parent_edge(["K10", "L9"], parent_hash="parent1", db=db)

    entry = kv_store.get_entry(child_hash, db=db)
    assert entry["parentHashes"] == ["parent1"]
    assert entry["result"] is None  # bare - never evaluated


def test_add_parent_edge_is_idempotent_and_supports_multiple_parents(db):
    child_hash = kv_store.add_parent_edge(["K10", "L9"], parent_hash="parent1", db=db)
    kv_store.add_parent_edge(["K10", "L9"], parent_hash="parent1", db=db)  # duplicate, no-op
    kv_store.add_parent_edge(["K10", "L9"], parent_hash="parent2", db=db)  # a genuine transposition

    assert kv_store.get_entry(child_hash, db=db)["parentHashes"] == ["parent1", "parent2"]


# ─── propagate_book_status: the end-to-end scenario ──────────────────────────


def test_propagation_proves_up_two_levels_then_reverts_on_a_new_unresolved_child(db):
    """Grandparent G -> Parent P -> children A, B. Proves A and B as LOSS,
    which should prove P WIN and, in turn, G LOSS. Then widens P's
    allowedMoves to include a brand-new move "J10" that was never evaluated
    (not even in P's own topMoves - see compute_book_solved_status's
    docstring on why allowedMoves is authoritative, not just a topMoves
    filter) and confirms P - and G, cascading further up - correctly revert
    to UNSOLVED rather than keeping a now-unsound conclusion."""
    g_moves = []
    p_moves = ["K10"]
    a_moves = ["K10", "L9"]
    b_moves = ["K10", "L8"]

    g_hash = kv_store.save_entry(g_moves, result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "K10"}]}, db=db)
    p_hash = kv_store.save_entry(
        p_moves, result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "L9"}, {"move": "L8"}]}, db=db
    )
    kv_store.add_parent_edge(p_moves, parent_hash=g_hash, db=db)

    # Nothing's resolved yet.
    kv_store.propagate_book_status(g_hash, db=db)
    assert kv_store.get_entry(g_hash, db=db)["bookSolvedStatus"] == "UNSOLVED"

    # Prove A as LOSS - not enough on its own (B still unresolved).
    a_hash = kv_store.add_parent_edge(a_moves, parent_hash=p_hash, db=db)
    kv_store.save_entry(a_moves, result={"solvedStatus": "SOLVED_LOSS", "topMoves": []}, db=db)
    kv_store.propagate_book_status(a_hash, db=db)
    assert kv_store.get_entry(p_hash, db=db)["bookSolvedStatus"] == "UNSOLVED"

    # Prove B as LOSS too - now every child of P is LOSS, so P proves WIN,
    # which in turn proves G LOSS (any WIN among G's children -> LOSS).
    b_hash = kv_store.add_parent_edge(b_moves, parent_hash=p_hash, db=db)
    kv_store.save_entry(b_moves, result={"solvedStatus": "SOLVED_LOSS", "topMoves": []}, db=db)
    kv_store.propagate_book_status(b_hash, db=db)
    assert kv_store.get_entry(p_hash, db=db)["bookSolvedStatus"] == "SOLVED_WIN"
    assert kv_store.get_entry(g_hash, db=db)["bookSolvedStatus"] == "SOLVED_LOSS"

    # Now add a brand-new, never-evaluated candidate "J10" to P's allowed set.
    kv_store.save_entry(p_moves, allowed_moves=["L9", "L8", "J10"], db=db)
    kv_store.propagate_book_status(p_hash, db=db)

    # P can no longer claim WIN - J10 is unresolved and might refute it - and
    # that reversion must cascade back up to G too, not just stop at P.
    assert kv_store.get_entry(p_hash, db=db)["bookSolvedStatus"] == "UNSOLVED"
    assert kv_store.get_entry(g_hash, db=db)["bookSolvedStatus"] == "UNSOLVED"


def test_propagation_proves_a_win_from_moves_never_independently_expanded(db):
    """Real bug this reproduces: a single massive search can fully prove
    several of its own replies as SOLVED_LOSS internally (result["topMoves"])
    without any of them ever becoming their own independently-searched
    position - get_group_status alone has nothing to find for a move like
    that (no book_db entry of its own exists at all, or it's still just a
    bare, untouched stub from add_parent_edge), so compute_book_solved_status
    used to treat "never independently searched" as "unproven" instead of
    falling back to this search's own already-settled one-ply read, and the
    position stayed UNSOLVED forever despite every one of its own replies
    already being a proven loss."""
    moves = ["K10"]
    result = {
        "solvedStatus": "UNSOLVED",  # this search's own bounded run never itself proved the root
        "topMoves": [
            {"move": "L9", "status": "SOLVED_LOSS"},
            {"move": "L8", "status": "SOLVED_LOSS"},
            {"move": "M11", "status": "SOLVED_LOSS"},
        ],
    }
    hash_hex = kv_store.save_entry(moves, result=result, db=db)
    # None of L9/L8/M11 has ever been independently touched - no add_parent_edge,
    # no evaluate_position, no entry of any kind.

    kv_store.propagate_book_status(hash_hex, db=db)

    assert kv_store.get_entry(hash_hex, db=db)["bookSolvedStatus"] == "SOLVED_WIN"


# ─── compute_book_best_move / bookBestMove propagation ───────────────────────


def test_compute_book_best_move_picks_the_highest_value_unsolved_candidate(db):
    moves = ["K10"]
    result = {
        "solvedStatus": "UNSOLVED",
        "topMoves": [
            {"move": "L9", "status": "UNSOLVED", "avgValue": 0.2},
            {"move": "L8", "status": "UNSOLVED", "avgValue": 0.7},
        ],
    }
    hash_hex = kv_store.save_entry(moves, result=result, db=db)

    best_move, best_value = kv_store.compute_book_best_move(kv_store.get_entry(hash_hex, db=db), db=db)

    assert best_move == "L8"
    # Flipped from L8's own avgValue (0.7): compute_book_best_move's returned
    # value matches result["rootAvgValue"]'s convention (whoever just moved
    # *into* this position), not the perspective used to rank candidates
    # against each other - see the function's own docstring.
    assert best_value == -0.7


def test_compute_book_best_move_prefers_a_proven_win_over_a_higher_value_unsolved_move(db):
    moves = ["K10"]
    result = {
        "solvedStatus": "UNSOLVED",
        "topMoves": [
            {"move": "L9", "status": "UNSOLVED", "avgValue": 0.9},
            {"move": "L8", "status": "SOLVED_WIN", "avgValue": 0.1},
        ],
    }
    hash_hex = kv_store.save_entry(moves, result=result, db=db)

    best_move, _ = kv_store.compute_book_best_move(kv_store.get_entry(hash_hex, db=db), db=db)

    assert best_move == "L8"


def test_compute_book_best_move_prefers_a_childs_own_deeper_value_over_the_stale_one_ply_read(db):
    """Real bug this reproduces: L8 looks better by the parent's own one-ply
    read alone (0.2 > 0.1), but L9's own child has since been independently,
    deeply searched and found to be much better once you look one ply
    further - a fact result["bestMove"] (the parent's frozen snapshot) has
    no way to reflect."""
    moves = ["K10"]
    result = {
        "solvedStatus": "UNSOLVED",
        "topMoves": [
            {"move": "L9", "status": "UNSOLVED", "avgValue": 0.1},
            {"move": "L8", "status": "UNSOLVED", "avgValue": 0.2},
        ],
    }
    hash_hex = kv_store.save_entry(moves, result=result, db=db)
    kv_store.save_entry(
        moves + ["L9"],
        result={"solvedStatus": "UNSOLVED", "bestMove": "M7", "topMoves": [{"move": "M7", "avgValue": -0.9}]},
        db=db,
    )

    best_move, best_value = kv_store.compute_book_best_move(kv_store.get_entry(hash_hex, db=db), db=db)

    assert best_move == "L9"
    assert best_value == pytest.approx(-0.9)  # flipped - see the other test's comment above


def test_compute_book_best_move_prefers_a_childs_own_live_best_value_over_its_frozen_snapshot(db):
    """Real bug this reproduces, one recursion level deeper than the test
    above: L9's own child (a grandchild of K10) has itself been searched
    deeper since L9's own last search, and propagate_book_status already
    recomputed L9's own live bookBestMove/bookBestValue to reflect that - but
    value_for was still reading L9's own frozen result["bestMove"] snapshot
    instead of that live, more-informed number, so K10's own ranking never
    found out. Numbers chosen so the two methods disagree on the winner
    outright (not just the margin): L9 looks only mildly good by its own
    frozen one-ply read (0.05, worse than L8's 0.2) but is actually far
    better once its own child's deeper search is taken into account (0.9)."""
    moves = ["K10"]
    result = {
        "solvedStatus": "UNSOLVED",
        "topMoves": [
            {"move": "L9", "status": "UNSOLVED", "avgValue": 0.1},
            {"move": "L8", "status": "UNSOLVED", "avgValue": 0.2},
        ],
    }
    hash_hex = kv_store.save_entry(moves, result=result, db=db)
    l9_hash = kv_store.save_entry(
        _descend(moves, "L9"),
        result={"solvedStatus": "UNSOLVED", "bestMove": "M7", "topMoves": [{"move": "M7", "avgValue": 0.05}]},
        db=db,
    )
    kv_store.save_entry(
        _descend(moves, "L9", "M7"),
        result={"solvedStatus": "UNSOLVED", "bestMove": "N6", "topMoves": [{"move": "N6", "avgValue": 0.9}]},
        db=db,
    )
    kv_store.propagate_book_status(l9_hash, db=db)  # L9's own bookBestMove/bookBestValue now reflect M7's deeper value

    best_move, best_value = kv_store.compute_book_best_move(kv_store.get_entry(hash_hex, db=db), db=db)

    assert best_move == "L9"
    assert best_value == pytest.approx(-0.9)


def test_propagate_book_status_updates_best_move_when_it_is_removed(db):
    """Issue this reproduces: removing the current best move used to leave
    the parent's bestMove pointing at a move that's no longer even allowed."""
    moves = ["K10"]
    result = {
        "solvedStatus": "UNSOLVED",
        "topMoves": [
            {"move": "L9", "status": "UNSOLVED", "avgValue": 0.9},
            {"move": "L8", "status": "UNSOLVED", "avgValue": 0.1},
        ],
    }
    hash_hex = kv_store.save_entry(moves, result=result, db=db)
    kv_store.propagate_book_status(hash_hex, db=db)
    assert kv_store.get_entry(hash_hex, db=db)["bookBestMove"] == "L9"

    kv_store.save_entry(moves, allowed_moves=["L8"], db=db)  # L9 removed
    kv_store.propagate_book_status(hash_hex, db=db)

    assert kv_store.get_entry(hash_hex, db=db)["bookBestMove"] == "L8"


def test_propagate_book_status_updates_parent_best_move_when_a_childs_own_value_improves(db):
    """The other issue this fixes: deepening/re-running a child's own search
    can reveal it's actually the better choice, but propagate_book_status
    only used to recompute bookSolvedStatus - bookBestMove needs the exact
    same recompute-and-propagate-to-parents treatment, or a parent never
    finds out."""
    moves = ["K10"]
    result = {
        "solvedStatus": "UNSOLVED",
        "topMoves": [
            {"move": "L9", "status": "UNSOLVED", "avgValue": 0.1},
            {"move": "L8", "status": "UNSOLVED", "avgValue": 0.2},
        ],
    }
    hash_hex = kv_store.save_entry(moves, result=result, db=db)
    l9_hash = kv_store.add_parent_edge(moves + ["L9"], parent_hash=hash_hex, db=db)
    kv_store.add_parent_edge(moves + ["L8"], parent_hash=hash_hex, db=db)
    kv_store.propagate_book_status(hash_hex, db=db)
    assert kv_store.get_entry(hash_hex, db=db)["bookBestMove"] == "L8"

    # L9's own child gets independently, deeply re-evaluated - propagating
    # from *there* (not from the parent) must still update the parent.
    kv_store.save_entry(
        moves + ["L9"],
        result={"solvedStatus": "UNSOLVED", "bestMove": "M7", "topMoves": [{"move": "M7", "avgValue": -0.9}]},
        db=db,
    )
    kv_store.propagate_book_status(l9_hash, db=db)

    assert kv_store.get_entry(hash_hex, db=db)["bookBestMove"] == "L9"


# ─── find_deepest_promising_leaf: the "Depth Search" button's own traversal ──


def test_find_deepest_promising_leaf_returns_moves_unchanged_for_a_never_seen_position(db):
    leaf = kv_store.find_deepest_promising_leaf(["K10"], db=db)

    assert leaf == ["K10"]


def test_find_deepest_promising_leaf_descends_one_level_to_an_unexpanded_child(db):
    moves = ["K10"]
    result = {
        "solvedStatus": "UNSOLVED",
        "topMoves": [
            {"move": "L9", "status": "UNSOLVED", "avgValue": 0.9},
            {"move": "L8", "status": "UNSOLVED", "avgValue": 0.1},
        ],
    }
    kv_store.save_entry(moves, result=result, db=db)  # L9/L8 have no entries of their own at all yet

    leaf = kv_store.find_deepest_promising_leaf(moves, db=db)

    assert leaf == _descend(moves, "L9")  # the higher-value candidate - and the real next thing to search


def test_find_deepest_promising_leaf_chains_through_multiple_expanded_levels(db):
    moves = ["K10"]
    kv_store.save_entry(
        moves,
        result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "L9", "status": "UNSOLVED", "avgValue": 0.5}]},
        db=db,
    )
    kv_store.save_entry(
        _descend(moves, "L9"),
        result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "M7", "status": "UNSOLVED", "avgValue": 0.5}]},
        db=db,
    )
    # M7 itself has no entry yet - the real frontier, two levels down.

    leaf = kv_store.find_deepest_promising_leaf(moves, db=db)

    assert leaf == _descend(moves, "L9", "M7")


def test_find_deepest_promising_leaf_lands_on_a_proven_but_never_independently_searched_stub(db):
    """The self-healing case: a move the parent's own one-ply engine read
    already proved SOLVED_LOSS (resolving the parent to SOLVED_WIN via
    compute_book_solved_status's engine-status fallback) without that move
    ever being independently searched - still a bare add_parent_edge stub,
    no result of its own. find_deepest_promising_leaf should land exactly
    there, regardless of the parent already being solved - that's precisely
    how such a stub gets turned into real, independently-verified data."""
    moves = ["K10"]
    result = {"solvedStatus": "UNSOLVED", "topMoves": [{"move": "L9", "status": "SOLVED_LOSS", "avgValue": -1.0}]}
    hash_hex = kv_store.save_entry(moves, result=result, db=db)
    kv_store.add_parent_edge(moves + ["L9"], parent_hash=hash_hex, db=db)  # bare stub - no result
    kv_store.propagate_book_status(hash_hex, db=db)
    assert kv_store.get_entry(hash_hex, db=db)["bookSolvedStatus"] == "SOLVED_WIN"  # sanity: already "solved"

    leaf = kv_store.find_deepest_promising_leaf(moves, db=db)

    assert leaf == _descend(moves, "L9")


def test_find_deepest_promising_leaf_stops_at_a_terminal_node_with_no_candidates(db):
    """A position that's been searched but found no (or no longer has any)
    candidate moves - compute_book_best_move returns (None, None) for it -
    is the end of the line, not an infinite loop."""
    moves = ["K10"]
    kv_store.save_entry(moves, result={"solvedStatus": "SOLVED_DRAW", "topMoves": []}, db=db)

    leaf = kv_store.find_deepest_promising_leaf(moves, db=db)

    assert leaf == moves


def test_find_deepest_promising_leaf_stops_at_a_shallow_node_the_selection_can_deepen(db):
    """With target_visits/use_nn passed, a node on the way down that the
    *current* selection would actually improve on (see can_deepen_entry)
    wins over continuing to the frontier - re-running a shallow,
    heuristic-only node with the NN evaluator is worth more than pushing an
    already-well-searched line one more ply deeper."""
    moves = ["K10"]
    kv_store.save_entry(
        moves,
        result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "L9", "status": "UNSOLVED", "avgValue": 0.5}]},
        target_visits=100,
        used_nn=False,
        db=db,
    )
    # L9 itself has no entry yet - would normally be the frontier.

    leaf = kv_store.find_deepest_promising_leaf(moves, db=db, target_visits=50_000, use_nn=True)

    assert leaf == moves  # deepened in place, not descended to L9


def test_find_deepest_promising_leaf_keeps_descending_past_a_node_the_selection_cannot_deepen(db):
    """The flip side: a node already searched at or beyond the current
    selection's own visits/evaluator isn't deepenable, so the traversal
    passes through it exactly as it would with no selection at all."""
    moves = ["K10"]
    kv_store.save_entry(
        moves,
        result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "L9", "status": "UNSOLVED", "avgValue": 0.5}]},
        target_visits=100,
        used_nn=False,
        db=db,
    )

    leaf = kv_store.find_deepest_promising_leaf(moves, db=db, target_visits=100, use_nn=False)

    assert leaf == _descend(moves, "L9")


def test_find_deepest_promising_leaf_keeps_pushing_an_unsolved_best_move_deeper_regardless_of_maturity(db):
    """The best-known move should always be pushed deeper as long as it's
    still UNSOLVED - even once its own current ply has already been
    searched to (or past) the requested target_visits/evaluator, with
    nothing left to gain from re-running it at that same depth. Only a
    proven loss should turn the walk aside to another candidate (see the
    test below) - an ordinary strong, merely-already-searched move never
    should."""
    moves = ["K10"]
    kv_store.save_entry(
        moves,
        result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "L9", "status": "UNSOLVED", "avgValue": 0.9}]},
        allowed_moves=["L9", "L8"],  # L8: forced in by hand, never found by the engine's own search
        target_visits=100,
        used_nn=False,
        db=db,
    )
    # L9 already searched to exactly this selection's own target_visits -
    # can_deepen_entry on it is False, i.e. "mature" - but it's still
    # UNSOLVED, not a proven loss.
    kv_store.save_entry(
        _descend(moves, "L9"),
        result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "M7", "status": "UNSOLVED", "avgValue": 0.5}]},
        target_visits=100,
        used_nn=False,
        db=db,
    )
    # M7 has no entry at all yet - the natural next leaf one ply further down.

    leaf = kv_store.find_deepest_promising_leaf(moves, db=db, target_visits=100, use_nn=False)

    assert leaf == _descend(moves, "L9", "M7")


def test_find_deepest_promising_leaf_falls_back_to_an_unvisited_sibling_once_the_best_move_is_a_proven_loss(db):
    """A manually-added allowedMove the engine's own search never ranked (so
    it has no value to compare by) would never win compute_book_best_move's
    own ranking over an UNSOLVED best move, so a pure best-move walk would
    just keep pushing the engine's actual best reply deeper forever and
    never reach it. But once that best reply is itself a proven loss (and,
    since compute_book_best_move's own ranking already prefers any
    non-loss candidate over a losing one, that only happens once every
    *known* candidate loses), there's nothing left to gain by continuing to
    push a losing line deeper - the walk should pick up a neglected,
    never-independently-searched sibling instead."""
    moves = ["K10"]
    kv_store.save_entry(
        moves,
        result={
            "solvedStatus": "UNSOLVED",
            "topMoves": [
                {"move": "L9", "status": "SOLVED_LOSS", "avgValue": -0.1},
                {"move": "L8", "status": "SOLVED_LOSS", "avgValue": -0.9},  # worse, but forced in by hand too
            ],
        },
        allowed_moves=["L9", "L8"],
        target_visits=100,
        used_nn=False,
        db=db,
    )
    # L9 independently searched and fully proven SOLVED_LOSS in its own
    # right - the less-bad of the two by avgValue, so it's still
    # compute_book_best_move's own pick between them.
    l9_hash = kv_store.save_entry(
        _descend(moves, "L9"), result={"solvedStatus": "SOLVED_LOSS", "topMoves": []}, db=db
    )
    kv_store.propagate_book_status(l9_hash, db=db)
    # L8 itself has no entry at all - never independently searched, only
    # known (via K10's own one-ply read above) to lose too.

    leaf = kv_store.find_deepest_promising_leaf(moves, db=db, target_visits=100, use_nn=False)

    assert leaf == _descend(moves, "L8")


def test_find_deepest_promising_leaf_display_translates_each_step_back_to_the_callers_own_orientation(db):
    """["A1", "B2"] and ["A19", "B18"] are genuine board-symmetric twins
    (see the plain symmetry tests below) - but the latter is their shared
    canonical form (sym=0); the former needs a real, non-identity
    translation to reach it. The walk itself always has to work in that
    canonical frame (compute_book_best_move, book_db lookups, etc. all key
    off it) - the point of find_deepest_promising_leaf_display specifically
    is translating its chosen move back through the *caller's* own
    symmetry before returning, not handing back the canonical label
    unchanged."""
    moves = ["A1", "B2"]
    canonical_moves, _, sym = kv_store.canonicalize(moves)
    assert canonical_moves == ["A19", "B18"]
    assert sym != 0  # a real translation - the whole point of this fixture

    kv_store.save_entry(
        canonical_moves,
        result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "C3", "status": "UNSOLVED", "avgValue": 0.5}]},
        target_visits=100,
        used_nn=False,
        db=db,
    )
    # C3's own child has no entry at all - the natural leaf, one ply down.

    leaf = kv_store.find_deepest_promising_leaf_display(moves, db=db, target_visits=100, use_nn=False)

    assert leaf == [*moves, "R3"]  # C3 translated back through sym - not "C3" literally, and not re-canonicalized
    assert leaf != [*moves, "C3"]


# ─── can_deepen_entry: whether a selection would improve on an existing result ─


def test_can_deepen_entry_is_false_with_no_target_visits():
    assert kv_store.can_deepen_entry({"targetVisits": 100, "usedNN": False}, target_visits=None, use_nn=True) is False


def test_can_deepen_entry_is_true_for_strictly_more_visits_at_the_same_evaluator():
    entry = {"targetVisits": 100, "usedNN": False}
    assert kv_store.can_deepen_entry(entry, target_visits=200, use_nn=False) is True
    assert kv_store.can_deepen_entry(entry, target_visits=100, use_nn=False) is False


def test_can_deepen_entry_is_true_for_upgrading_to_the_nn_evaluator_even_with_fewer_visits():
    entry = {"targetVisits": 900_000_000, "usedNN": False}
    assert kv_store.can_deepen_entry(entry, target_visits=10_000, use_nn=True) is True


def test_can_deepen_entry_is_false_for_downgrading_away_from_the_nn_evaluator():
    entry = {"targetVisits": 10_000, "usedNN": True}
    assert kv_store.can_deepen_entry(entry, target_visits=900_000_000, use_nn=False) is False


# ─── symmetry: canonical-only storage merges twins automatically ─────────────


def test_symmetric_positions_resolve_to_the_same_entry(db):
    """["A1", "B2"] and ["A19", "B18"] are genuine board-symmetric twins
    (found empirically - see test_zobrist.py) despite being completely
    different literal move sequences. Under canonical-only storage there is
    no separate "twin" concept to bridge between two entries - saving via
    one move path IS saving the other; a later lookup through the other
    name finds the exact same entry, already resolved, with no group
    indirection involved."""
    a_hash = kv_store.save_entry(["A1", "B2"], result={"solvedStatus": "SOLVED_WIN", "topMoves": []}, db=db)
    kv_store.propagate_book_status(a_hash, db=db)

    b_hash = kv_store.save_entry(["A19", "B18"], db=db)  # merge-update, not a new entry

    assert b_hash == a_hash
    assert kv_store.get_entry(b_hash, db=db)["bookSolvedStatus"] == "SOLVED_WIN"


def test_propagation_reaches_a_parent_regardless_of_which_symmetric_name_was_used(db):
    """"A1" and "A19" are genuine board-symmetric twins - the exact same
    single-stone canonical entry (confirmed below), not two entries bridged
    by a group lookup. Proving a child reached from the "A1" name must be
    visible when the parent is later read back through its "A19" name too,
    since there is only ever the one entry."""
    parent_hash = kv_store.save_entry(
        ["A1"], result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "B2"}]}, db=db
    )
    # No result given here - a pure merge-update, so it doesn't clobber the
    # topMoves just saved above (see save_entry's docstring) - this call
    # exists only to prove "A19" names the same entry as "A1".
    assert kv_store.save_entry(["A19"], db=db) == parent_hash

    child_moves = _descend(["A1"], "B2")  # "A1" itself isn't canonical - see _descend's docstring
    child_hash = kv_store.add_parent_edge(child_moves, parent_hash=parent_hash, db=db)
    kv_store.save_entry(child_moves, result={"solvedStatus": "SOLVED_WIN", "topMoves": []}, db=db)
    kv_store.propagate_book_status(child_hash, db=db)

    assert kv_store.get_entry(parent_hash, db=db)["bookSolvedStatus"] == "SOLVED_LOSS"
    _, same_hash, _ = kv_store.canonicalize(["A19"])
    assert kv_store.get_entry(same_hash, db=db)["bookSolvedStatus"] == "SOLVED_LOSS"
