"""Tests for scripts/migrate_canonical_book.py. Builds fixtures that
replicate the OLD (pre-canonical-storage) schema by hand - physical-hash
keys carrying canonicalHash/sym fields, plus a "canon:" index - exactly
what api/kv_store.py wrote before the canonical-only storage refactor, so
these tests exercise the migration against the real shape it was written
to handle rather than a simplified stand-in.

Uses a temporary RocksDB (pytest's tmp_path) so this never touches the real
book_db - and never should: this script itself is only ever meant to run
against a copy (see its own module docstring)."""
import importlib.util
import json
from pathlib import Path

import pytest
from rocksdict import Rdict

kv_store = pytest.importorskip("api.kv_store", reason="pente_native not built; see README for build steps")
from api.zobrist import apply_symmetry, canonicalize, compute_hash  # noqa: E402

_SCRIPT_PATH = Path(__file__).resolve().parent.parent.parent / "scripts" / "migrate_canonical_book.py"
_spec = importlib.util.spec_from_file_location("migrate_canonical_book", _SCRIPT_PATH)
migrate_canonical_book = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migrate_canonical_book)


@pytest.fixture
def db(tmp_path):
    rdict = Rdict(str(tmp_path / "old_book.db"))
    yield rdict
    rdict.close()


def _old_save(db, moves, **kwargs):
    """Write one entry in the OLD physical-hash schema: keyed by
    compute_hash(moves), carrying canonicalHash/sym, plus a canon: index
    entry - mirrors api/kv_store.py's save_entry/add_canonical_member as
    they were before the canonical-only storage refactor. Returns the
    physical hash."""
    hash_hex = compute_hash(moves)
    _, canonical_hash, sym = canonicalize(moves)
    entry = {
        "moves": moves,
        "jobStatus": kwargs.get("job_status", "IDLE"),
        "date_started": kwargs.get("date_started", "2026-01-01T00:00:00+00:00"),
        "result": kwargs.get("result"),
        "allowedMoves": kwargs.get("allowed_moves"),
        "targetVisits": kwargs.get("target_visits"),
        "parentHashes": kwargs.get("parent_hashes", []),
        "bookSolvedStatus": kwargs.get("book_solved_status", "UNSOLVED"),
        "bookBestMove": kwargs.get("book_best_move"),
        "bookBestValue": kwargs.get("book_best_value"),
        "canonicalHash": canonical_hash,
        "sym": sym,
    }
    db[hash_hex] = json.dumps(entry)
    canon_key = f"canon:{canonical_hash}"
    members = json.loads(db[canon_key]) if canon_key in db else []
    if hash_hex not in members:
        members.append(hash_hex)
        db[canon_key] = json.dumps(members)
    return hash_hex


# ─── basic grouping / merging ─────────────────────────────────────────────


def test_dry_run_reports_without_writing_anything(db, tmp_path):
    _old_save(db, ["A1", "B2"], result={"solvedStatus": "UNSOLVED", "topMoves": []})
    before = dict(db.items())

    report = migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=False, db=db)

    assert report.entries_scanned == 1
    assert report.groups == 1
    assert dict(db.items()) == before  # untouched


def test_apply_merges_two_physical_twins_into_one_canonical_entry(db, tmp_path):
    # "A1","B2" and "A19","B18" are genuine board-symmetric twins (see
    # test_zobrist.py) - two separate physical entries under the old
    # scheme, reached by different real parents ("C3" and "D4" - distinct
    # single-stone positions, confirmed below to not themselves be twins).
    parent_a_hash = _old_save(db, ["C3"], result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "B2"}]})
    parent_b_hash = _old_save(db, ["D4"], result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "B18"}]})
    assert parent_a_hash != parent_b_hash  # sanity: these two aren't themselves twins

    a_result = {"solvedStatus": "SOLVED_WIN", "totalVisits": 500, "topMoves": []}
    _old_save(db, ["A1", "B2"], result=a_result, parent_hashes=[parent_a_hash])
    _old_save(db, ["A19", "B18"], parent_hashes=[parent_b_hash])  # bare stub, never evaluated

    report = migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    assert report.entries_scanned == 4
    assert report.groups == 3  # the child's shared group, plus each (non-twin) parent's own group
    canonical_moves, canonical_hash, sym = canonicalize(["A1", "B2"])
    entry = kv_store.get_entry(canonical_hash, db=db)
    assert entry is not None
    assert entry["moves"] == canonical_moves
    assert entry["result"]["solvedStatus"] == "SOLVED_WIN"
    assert entry["result"].get("bestMove") is None  # no bestMove in this fixture - sanity
    _, parent_a_canonical, _ = canonicalize(["C3"])
    _, parent_b_canonical, _ = canonicalize(["D4"])
    assert sorted(entry["parentHashes"]) == sorted([parent_a_canonical, parent_b_canonical])
    # Both of the child's old physical keys are gone - only its one
    # canonical key remains, alongside each parent's own canonical entry.
    assert set(db.keys()) == {canonical_hash, parent_a_canonical, parent_b_canonical, "queue:jobs"}


def test_apply_translates_the_winning_results_move_labels(db, tmp_path):
    """The kept result's move labels must be re-expressed in the shared
    canonical frame, not left in the winning member's own physical
    orientation."""
    candidate_move = "C3"
    twin_moves = ["A1", "B2"]
    _, _, twin_sym = canonicalize(twin_moves)
    expected_canonical_move = apply_symmetry(candidate_move, twin_sym)

    _old_save(
        db,
        twin_moves,
        result={
            "solvedStatus": "SOLVED_WIN",
            "totalVisits": 100,
            "bestMove": candidate_move,
            "topMoves": [{"move": candidate_move, "visits": 100, "status": "SOLVED_WIN"}],
        },
    )

    migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    _, canonical_hash, _ = canonicalize(twin_moves)
    entry = kv_store.get_entry(canonical_hash, db=db)
    assert entry["result"]["bestMove"] == expected_canonical_move
    assert entry["result"]["topMoves"][0]["move"] == expected_canonical_move


# ─── result conflicts ──────────────────────────────────────────────────────


def test_apply_prefers_solved_over_unsolved_result(db, tmp_path):
    _old_save(db, ["A1", "B2"], result={"solvedStatus": "UNSOLVED", "totalVisits": 900, "topMoves": []})
    _old_save(db, ["A19", "B18"], result={"solvedStatus": "SOLVED_WIN", "totalVisits": 100, "topMoves": []})

    report = migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    _, canonical_hash, _ = canonicalize(["A1", "B2"])
    entry = kv_store.get_entry(canonical_hash, db=db)
    assert entry["result"]["solvedStatus"] == "SOLVED_WIN"
    assert report.conflicts == []  # one UNSOLVED, one SOLVED - not a contradiction


def test_apply_flags_but_still_resolves_a_genuine_status_disagreement(db, tmp_path):
    """Two symmetric reads of the literal same position both claiming a
    (different) proof is a real contradiction, not noise - must be
    reported, with the higher-visits one still kept so migration produces
    something usable."""
    _old_save(db, ["A1", "B2"], result={"solvedStatus": "SOLVED_WIN", "totalVisits": 100, "topMoves": []})
    _old_save(db, ["A19", "B18"], result={"solvedStatus": "SOLVED_LOSS", "totalVisits": 900, "topMoves": []})

    report = migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    _, canonical_hash, _ = canonicalize(["A1", "B2"])
    entry = kv_store.get_entry(canonical_hash, db=db)
    assert entry["result"]["solvedStatus"] == "SOLVED_LOSS"  # higher visits (900) wins the tiebreak
    assert len(report.conflicts) == 1
    assert "disagree" in report.conflicts[0]


def test_apply_prefers_higher_visits_among_agreeing_results(db, tmp_path):
    _old_save(db, ["A1", "B2"], result={"solvedStatus": "UNSOLVED", "totalVisits": 100, "topMoves": []})
    _old_save(db, ["A19", "B18"], result={"solvedStatus": "UNSOLVED", "totalVisits": 900, "topMoves": []})

    report = migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    _, canonical_hash, _ = canonicalize(["A1", "B2"])
    entry = kv_store.get_entry(canonical_hash, db=db)
    assert entry["result"]["totalVisits"] == 900
    assert report.conflicts == []


# ─── allowedMoves union / conflicts ────────────────────────────────────────


def test_apply_unions_allowed_moves_from_both_members(db, tmp_path):
    twin_moves = ["A1", "B2"]
    other_twin_moves = ["A19", "B18"]
    _, _, sym_a = canonicalize(twin_moves)
    _, _, sym_b = canonicalize(other_twin_moves)
    move_only_in_a = apply_symmetry("C3", sym_a, inverse=True)
    move_only_in_b = apply_symmetry("D4", sym_b, inverse=True)

    _old_save(db, twin_moves, allowed_moves=[move_only_in_a])
    _old_save(db, other_twin_moves, allowed_moves=[move_only_in_b])

    report = migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    _, canonical_hash, _ = canonicalize(twin_moves)
    entry = kv_store.get_entry(canonical_hash, db=db)
    expected = sorted({apply_symmetry(move_only_in_a, sym_a), apply_symmetry(move_only_in_b, sym_b)})
    assert sorted(entry["allowedMoves"]) == expected
    assert len(report.conflicts) == 1  # the two sets genuinely differed before the union


def test_apply_does_not_flag_identical_allowed_moves_as_a_conflict(db, tmp_path):
    twin_moves = ["A1", "B2"]
    other_twin_moves = ["A19", "B18"]
    _, _, sym_a = canonicalize(twin_moves)
    _, _, sym_b = canonicalize(other_twin_moves)
    shared_canonical_move = "E5"
    move_in_a = apply_symmetry(shared_canonical_move, sym_a, inverse=True)
    move_in_b = apply_symmetry(shared_canonical_move, sym_b, inverse=True)

    _old_save(db, twin_moves, allowed_moves=[move_in_a])
    _old_save(db, other_twin_moves, allowed_moves=[move_in_b])

    report = migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    assert report.conflicts == []


# ─── within-entry symmetric-duplicate dedup ────────────────────────────────


def test_apply_collapses_within_position_symmetric_duplicates_too(db, tmp_path):
    """A single physical entry's own topMoves can carry symmetric
    duplicates predating dedupe_symmetric_moves (e.g. the forced center
    opening, searched before that fix shipped) - migration must collapse
    those too, not just merge across entries."""
    moves = ["K10"]
    canonical_moves, _, _ = canonicalize(moves)
    # "J9" and "L9" are both diagonal-adjacent to the center and symmetric
    # to each other from this fully-symmetric opening (see
    # test_kv_store.py's dedupe tests for the same relationship via A1/A19).
    result = {
        "solvedStatus": "UNSOLVED",
        "totalVisits": 1000,
        "topMoves": [
            {"move": "J9", "visits": 400, "status": "UNSOLVED"},
            {"move": "L9", "visits": 600, "status": "UNSOLVED"},
        ],
    }
    _old_save(db, moves, result=result)

    migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    _, canonical_hash, _ = canonicalize(moves)
    entry = kv_store.get_entry(canonical_hash, db=db)
    assert len(entry["result"]["topMoves"]) == 1
    assert entry["result"]["topMoves"][0]["visits"] == 600  # the higher-visit one survived


# ─── corrupt entries ────────────────────────────────────────────────────────


def test_apply_quarantines_an_entry_whose_key_does_not_match_its_moves(db, tmp_path):
    real_hash = _old_save(db, ["A1", "B2"])
    # Corrupt it by hand: swap its stored key for an unrelated one.
    raw = db[real_hash]
    del db[real_hash]
    db["0" * len(real_hash)] = raw

    report = migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    assert len(report.quarantined) == 1
    assert report.groups == 0


def test_apply_quarantines_an_entry_with_illegal_moves(db, tmp_path):
    db["deadbeef"] = json.dumps(
        {
            "moves": ["K10", "K10"],  # the same cell twice - illegal
            "jobStatus": "IDLE",
            "date_started": "2026-01-01T00:00:00+00:00",
            "result": None,
            "allowedMoves": None,
            "targetVisits": None,
            "parentHashes": [],
            "bookSolvedStatus": "UNSOLVED",
            "bookBestMove": None,
            "bookBestValue": None,
            "canonicalHash": "whatever",
            "sym": 0,
        }
    )

    report = migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    assert len(report.quarantined) == 1
    assert report.groups == 0


# ─── parentHashes translation ───────────────────────────────────────────────


def test_apply_translates_parent_hashes_to_their_own_canonical_form(db, tmp_path):
    # Parent stored physically as "A1" (not itself canonical - see
    # test_zobrist.py); child is its twin-of-a-twin via "A1","B2".
    parent_hash = _old_save(db, ["A1"], result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "B2"}]})
    _old_save(db, ["A1", "B2"], parent_hashes=[parent_hash])

    migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    _, child_canonical_hash, _ = canonicalize(["A1", "B2"])
    _, parent_canonical_hash, _ = canonicalize(["A1"])
    child_entry = kv_store.get_entry(child_canonical_hash, db=db)
    assert child_entry["parentHashes"] == [parent_canonical_hash]


def test_apply_drops_a_parent_hash_that_no_longer_exists(db, tmp_path):
    _old_save(db, ["A1", "B2"], parent_hashes=["some-pruned-parent-hash"])

    migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    _, canonical_hash, _ = canonicalize(["A1", "B2"])
    entry = kv_store.get_entry(canonical_hash, db=db)
    assert entry["parentHashes"] == []


# ─── end-to-end status propagation after migration ─────────────────────────


def test_apply_recomputes_book_solved_status_after_writing(db, tmp_path):
    """bookSolvedStatus/bookBestMove/bookBestValue are never merged by
    hand - propagate_book_status must actually run against the freshly
    written canonical entries, not leave them all at the UNSOLVED/None
    placeholder merge_group writes."""
    parent_hash = _old_save(
        db, ["K10"], result={"solvedStatus": "UNSOLVED", "topMoves": [{"move": "L9", "status": "UNSOLVED"}]}
    )
    _old_save(
        db,
        ["K10", "L9"],
        result={"solvedStatus": "SOLVED_LOSS", "topMoves": []},
        parent_hashes=[parent_hash],
    )

    migrate_canonical_book.migrate(str(tmp_path / "old_book.db"), apply=True, db=db)

    _, parent_canonical_hash, _ = canonicalize(["K10"])
    parent_entry = kv_store.get_entry(parent_canonical_hash, db=db)
    assert parent_entry["bookSolvedStatus"] == "SOLVED_WIN"  # its one child is a proven LOSS
