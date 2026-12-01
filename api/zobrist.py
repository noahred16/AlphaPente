"""Wrapper around the native pente_native extension (pybind11, see
src/PyBindings.cpp) for computing a position's Zobrist hash.

Hashing is cheap and called often (e.g. on every book lookup), unlike
api/engine.py's run_search (an expensive, long-running MCTS job) - so this
calls the real C++ function in-process instead of paying subprocess overhead
per call.
"""
import sys
from pathlib import Path

_BUILD_DIR = Path(__file__).resolve().parent.parent / "build"
if str(_BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(_BUILD_DIR))

import pente_native  # noqa: E402


def compute_hash(moves: list[str]) -> str:
    """Return the hex Zobrist hash of the position reached by `moves` (e.g.
    ["K10", "L9"]) from an empty board. Raises ValueError on an illegal move."""
    return pente_native.compute_hash(moves)


def compute_canonical_hash(moves: list[str]) -> tuple[str, int]:
    """Return (hash, sym) for the position reached by `moves`: a hash that's
    invariant under the 8 board symmetries (so positions that are
    rotations/reflections of each other share the same value), and which of
    those 8 symmetries (0-7) maps this specific physical position to that
    canonical form - see apply_symmetry. Raises ValueError on an illegal move."""
    return pente_native.compute_canonical_hash(moves)


def apply_symmetry(move: str, sym: int, inverse: bool = False) -> str:
    """Apply symmetry `sym` (or its inverse) to a move label, returning the
    transformed label - e.g. to re-express a move found via one orientation's
    search in a different orientation's coordinate frame. Raises ValueError
    if `move` isn't a well-formed move label."""
    return pente_native.apply_symmetry(move, sym, inverse)


def canonicalize(moves: list[str]) -> tuple[list[str], str, int]:
    """Re-express `moves` in its own canonical orientation.

    Returns (canonical_moves, canonical_hash, sym): `moves` with every label
    passed through apply_symmetry(sym), the resulting (symmetry-invariant)
    position hash, and the symmetry index used to get there - the inverse of
    which re-expresses anything in canonical coordinates (a stored result's
    move labels, an echoed-back move list) back into `moves`' own original
    orientation. This is the sole place book_db's key scheme is derived from
    a caller-supplied move list - see api/kv_store.py's module docstring.

    Idempotent: canonicalizing an already-canonical `moves` returns it
    unchanged (sym=0) - compute_canonical_hash always finds the identity
    transform already optimal once a position is in its own canonical form,
    so re-running this on its own output is always a safe no-op, never a
    second, different transform.

    Each position in a move sequence has its OWN independent canonical
    orientation - it is NOT inherited from a prefix's. Appending one real
    move to an already-canonical prefix does not, in general, keep the
    longer sequence canonical (the extra stone can shift which of the 8
    orientations has the smallest whole-board hash) - so every caller that
    walks move-by-move (e.g. find_deepest_promising_leaf) must re-canonicalize
    at every step, never just concatenate onto a previously-canonical prefix.
    """
    canonical_hash, sym = compute_canonical_hash(moves)
    canonical_moves = [apply_symmetry(m, sym) for m in moves]
    return canonical_moves, canonical_hash, sym
