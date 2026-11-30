"""One-time offline migration: convert a pre-canonical-storage book_db copy
into the current canonical-only schema (see api/kv_store.py's module
docstring).

SAFETY: only ever point this at a COPY of book_db, never the live one. See
BookBuilderArchitecture.md's "never bulk-modify existing data" rule - this
script is the one deliberate exception, and it earns that exception
specifically by never touching the real database: it operates on whatever
path you hand it, defaults to a dry run that only reports what it found,
and the live book_db only ever gets replaced by a separate, manual, reviewed
swap-in afterward (stop api+worker, replace the book_data volume's
contents, restart) - never by this script itself.

Usage:
    python scripts/migrate_canonical_book.py <path-to-copy>            # dry run, report only
    python scripts/migrate_canonical_book.py <path-to-copy> --apply    # actually rewrite the copy

What it does:
  1. Reads every physical-hash position entry in the old schema, ignoring
     the obsolete "canon:" index and the "queue:jobs" registry (both
     dropped by the canonical-only schema - a fresh, empty registry is
     written in their place).
  2. Re-canonicalizes each entry's own `moves` fresh - never trusts a
     possibly-stale stored canonicalHash/sym field. An entry whose stored
     key doesn't match compute_hash(moves), or whose moves don't replay
     legally, is quarantined (reported, excluded) rather than allowed to
     poison a group.
  3. Groups entries by canonical hash and merges each group into exactly
     one entry:
       - result: the member with a SOLVED status wins over an UNSOLVED
         one; among same-status members, the higher totalVisits wins. Two
         members both reporting a (different) SOLVED status is a genuine
         contradiction (both are reads of the literal same position) and
         is reported as a conflict, not silently resolved - the
         higher-visits one is still picked, deliberately, so migration
         always produces something usable.
       - allowedMoves: the union of every member's set, translated into
         canonical coordinates - a human having approved different-looking
         sets on two symmetric orientations is reported as a conflict
         (never silently dropped - the union is still kept).
       - parentHashes: the union of every member's parents, each
         translated to THAT parent's own canonical hash.
       - bookSolvedStatus/bookBestMove/bookBestValue: never merged by
         hand - recomputed fresh via the real propagate_book_status once
         every canonical entry has been written.
  4. Also runs dedupe_symmetric_moves/dedupe_symmetric_allowed_moves
     (api/kv_store.py) against each merged entry's own result/allowedMoves,
     since a single physical entry can itself carry within-position
     symmetric duplicates predating that fix.
  5. On --apply: clears the copy entirely and writes only the resulting
     canonical entries plus a freshly-emptied queue registry - a full
     rewrite, not an incremental patch, so nothing from the old scheme
     (or anything orphaned) can linger alongside the new one.
"""
import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rocksdict import Rdict  # noqa: E402

from api.kv_store import dedupe_symmetric_allowed_moves, dedupe_symmetric_moves, propagate_book_status  # noqa: E402
from api.zobrist import apply_symmetry, canonicalize, compute_hash  # noqa: E402

_QUEUE_REGISTRY_KEY = "queue:jobs"


class Report:
    """Everything worth telling a human about, accumulated across the run.
    Printed in full before anything is ever written - see print_summary."""

    def __init__(self):
        self.entries_scanned = 0
        self.groups = 0
        self.quarantined: list[tuple[str, str]] = []  # (hash, reason)
        self.conflicts: list[str] = []

    def print_summary(self, written: int | None = None):
        print(f"Entries scanned:           {self.entries_scanned}")
        print(f"Canonical groups produced: {self.groups}")
        print(f"Quarantined (corrupt):     {len(self.quarantined)}")
        for hash_hex, reason in self.quarantined:
            print(f"  - {hash_hex}: {reason}")
        print(f"Conflicts needing a look:  {len(self.conflicts)}")
        for conflict in self.conflicts:
            print(f"  - {conflict}")
        if written is not None:
            print(f"Entries written:           {written}")


def load_old_entries(db: Rdict) -> dict[str, dict]:
    """Every physical-hash position entry in `db`, keyed by its stored
    hash - skips the "canon:" index and the "queue:jobs" registry, both
    obsolete under the canonical-only schema."""
    entries = {}
    for key, raw in db.items():
        if key == _QUEUE_REGISTRY_KEY or key.startswith("canon:"):
            continue
        entries[key] = json.loads(raw)
    return entries


def group_by_canonical_hash(
    old_entries: dict[str, dict], report: Report
) -> dict[str, list[tuple[str, int, dict]]]:
    """Validate and re-canonicalize every entry, grouping by canonical
    hash. Each group's members are (physical_hash, sym, entry) tuples,
    where `sym` maps that member's own `moves` onto the shared canonical
    form (see apply_symmetry)."""
    groups: dict[str, list[tuple[str, int, dict]]] = defaultdict(list)
    for hash_hex, entry in old_entries.items():
        moves = entry.get("moves")
        try:
            real_hash = compute_hash(moves)
        except (ValueError, TypeError) as e:
            report.quarantined.append((hash_hex, f"moves {moves!r} don't replay legally: {e}"))
            continue
        if real_hash != hash_hex:
            report.quarantined.append(
                (hash_hex, f"stored key doesn't match compute_hash(moves) ({real_hash}) - corrupt or hand-edited")
            )
            continue
        _, canonical_hash, sym = canonicalize(moves)
        groups[canonical_hash].append((hash_hex, sym, entry))
    return groups


def _translate_result(result: dict, sym: int) -> dict:
    """Re-express a result's move labels (bestMove, topMoves[].move)
    forward through `sym` into canonical coordinates - the direction
    save_entry's contract requires (see api/kv_store.py)."""
    translated = dict(result)
    if translated.get("bestMove") is not None:
        translated["bestMove"] = apply_symmetry(translated["bestMove"], sym)
    translated["topMoves"] = [{**m, "move": apply_symmetry(m["move"], sym)} for m in result.get("topMoves", [])]
    return translated


def resolve_result(
    canonical_hash: str, members: list[tuple[str, int, dict]], report: Report
) -> dict | None:
    """The winning member's result (if any member has one), translated
    into canonical coordinates - see the module docstring's conflict
    rules. None if no member was ever evaluated."""
    candidates = [(h, s, e) for h, s, e in members if e.get("result") is not None]
    if not candidates:
        return None

    def rank(item):
        _, _, entry = item
        result = entry["result"]
        status = result.get("solvedStatus", "UNSOLVED")
        return (0 if status != "UNSOLVED" else 1, -result.get("totalVisits", 0), entry.get("date_started") or "")

    candidates.sort(key=rank)

    solved_statuses = {
        e["result"].get("solvedStatus", "UNSOLVED") for _, _, e in candidates
    } - {"UNSOLVED"}
    if len(solved_statuses) > 1:
        report.conflicts.append(
            f"{canonical_hash}: symmetric members disagree on solved status {sorted(solved_statuses)} - "
            f"moves involved: {[e['moves'] for _, _, e in candidates]}"
        )

    _, winner_sym, winner_entry = candidates[0]
    return _translate_result(winner_entry["result"], winner_sym)


def resolve_allowed_moves(
    canonical_hash: str, members: list[tuple[str, int, dict]], report: Report
) -> list[str] | None:
    """The union of every member's allowedMoves, translated into canonical
    coordinates - None only if every member's own allowedMoves was None
    ("nothing restricted yet"). Flags (but still unions - never silently
    drops a human's explicit approval) members whose translated sets
    genuinely differ."""
    per_member_sets = []
    for _, sym, entry in members:
        allowed = entry.get("allowedMoves")
        if allowed is None:
            continue
        per_member_sets.append(frozenset(apply_symmetry(m, sym) for m in allowed))

    if not per_member_sets:
        return None

    union = set().union(*per_member_sets)
    if len(set(per_member_sets)) > 1:
        report.conflicts.append(
            f"{canonical_hash}: symmetric members have different allowedMoves sets "
            f"{[sorted(s) for s in per_member_sets]} - unioned to {sorted(union)}"
        )
    return sorted(union)


def resolve_parent_hashes(
    members: list[tuple[str, int, dict]], old_entries: dict[str, dict]
) -> list[str]:
    """The union of every member's parentHashes, each translated to THAT
    parent's own canonical hash (looked up by replaying its own stored
    `moves`). A parent no longer present in `old_entries` (already pruned)
    is dropped silently, same tolerance delete_position_if_orphaned's own
    cleanup already has elsewhere."""
    canonical_parents = set()
    for _, _, entry in members:
        for parent_hash in entry.get("parentHashes", []):
            parent_entry = old_entries.get(parent_hash)
            if parent_entry is None:
                continue
            try:
                _, parent_canonical_hash, _ = canonicalize(parent_entry["moves"])
            except (ValueError, TypeError):
                continue
            canonical_parents.add(parent_canonical_hash)
    return sorted(canonical_parents)


def merge_group(
    canonical_hash: str, members: list[tuple[str, int, dict]], old_entries: dict[str, dict], report: Report
) -> dict:
    """Merge one canonical-hash group into the single entry that will be
    written under `canonical_hash` - see the module docstring for the
    per-field rules."""
    canonical_moves, _, _ = canonicalize(members[0][2]["moves"])

    result = resolve_result(canonical_hash, members, report)
    allowed_moves = resolve_allowed_moves(canonical_hash, members, report)
    parent_hashes = resolve_parent_hashes(members, old_entries)

    # A single physical entry can itself carry within-position symmetric
    # duplicates predating dedupe_symmetric_moves (e.g. a search run before
    # that fix shipped) - collapse those too, not just the cross-entry
    # duplication this script primarily exists for.
    if result is not None:
        result["topMoves"] = dedupe_symmetric_moves(canonical_moves, result["topMoves"])
    if allowed_moves is not None:
        allowed_moves = dedupe_symmetric_allowed_moves(canonical_moves, allowed_moves)

    date_started = min(
        (e.get("date_started") for _, _, e in members if e.get("date_started")),
        default=None,
    )
    # targetVisits/jobStatus come from whichever member's result was kept
    # (None/"IDLE" if no member was ever evaluated) - matches that result,
    # rather than an arbitrary other member's.
    result_source = next((e for _, _, e in members if e.get("result") is not None), members[0][2])

    return {
        "moves": canonical_moves,
        "jobStatus": "IDLE",  # an offline migration - nothing is ever mid-flight
        "date_started": date_started or datetime.now(timezone.utc).isoformat(),
        "result": result,
        "allowedMoves": allowed_moves,
        "targetVisits": result_source.get("targetVisits"),
        "parentHashes": parent_hashes,
        # Never merged by hand - recomputed fresh via propagate_book_status
        # once every canonical entry has actually been written (see migrate()).
        "bookSolvedStatus": "UNSOLVED",
        "bookBestMove": None,
        "bookBestValue": None,
    }


def migrate(db_path: str, apply: bool, db: Rdict | None = None) -> Report:
    """`db` is a test-only escape hatch (defaults to opening `db_path`
    itself) - RocksDB allows only one read-write handle on a path at a
    time, so a test holding its own handle open on a temporary path passes
    it through here rather than trying to open a second one. Real callers
    (main() below) never pass it."""
    owns_db = db is None
    if owns_db:
        db = Rdict(db_path)
    try:
        old_entries = load_old_entries(db)
        report = Report()
        report.entries_scanned = len(old_entries)

        groups = group_by_canonical_hash(old_entries, report)
        report.groups = len(groups)

        merged = {
            canonical_hash: merge_group(canonical_hash, members, old_entries, report)
            for canonical_hash, members in groups.items()
        }

        report.print_summary(written=len(merged) if apply else None)

        if not apply:
            print("\nDry run - nothing written. Re-run with --apply to write these results.")
            return report

        print("\nApplying: clearing the copy and writing the canonical set...")
        for key in list(db.keys()):
            del db[key]
        for canonical_hash, entry in merged.items():
            db[canonical_hash] = json.dumps(entry)
        db[_QUEUE_REGISTRY_KEY] = json.dumps({})

        for canonical_hash in merged:
            propagate_book_status(canonical_hash, db=db)

        print(f"Wrote {len(merged)} canonical entries.")
        return report
    finally:
        if owns_db:
            db.close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("db_path", help="Path to a COPY of book_db - never the live one.")
    parser.add_argument(
        "--apply", action="store_true", help="Actually rewrite the copy (default: dry run, report only)."
    )
    args = parser.parse_args()

    db_path = Path(args.db_path).resolve()
    if not db_path.exists():
        sys.exit(f"{db_path} does not exist")
    # A lightweight guard, not a security boundary: refuses the one path
    # this repo's own tooling would ever point at the real book_db, so
    # forgetting to copy first fails fast instead of quietly operating on
    # production data. The actual safety here is procedural (always copy
    # first, per BookBuilderArchitecture.md) - this just catches the most
    # likely slip.
    if db_path == (_REPO_ROOT / "book.db").resolve():
        sys.exit(
            f"Refusing to run against {db_path} - this is the repo's real book_db, not a copy.\n"
            "Copy it first (stop api+worker, copy the book_data volume - see "
            "BookBuilderArchitecture.md's backup/restore procedure) and point this at the copy."
        )

    migrate(str(db_path), args.apply)


if __name__ == "__main__":
    main()
