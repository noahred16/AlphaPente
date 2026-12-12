"""Run the compiled game engine as a subprocess and parse its JSON search output.

See GameUtils::runSearchAndReportJSON (src/GameUtils.cpp) for the JSON shape.
"""
import json
import os
import subprocess
from pathlib import Path

# ENGINE_DIR env var lets docker-compose.yml point api/worker at a
# bind-mounted, Torch-enabled host build instead of the image's own
# NN-less one (see the api/worker services there for why).
ENGINE_DIR = Path(os.environ.get("ENGINE_DIR", str(Path(__file__).resolve().parent.parent / "build")))


class EngineError(RuntimeError):
    """Raised when the engine binary exits non-zero or produces bad output."""


def run_search(
    moves: list[str],
    iterations: int,
    engine: str = "pente",
    engine_dir: Path = ENGINE_DIR,
    use_nn: bool = False,
    min_root_visits: int = 0,
    top_n: int | None = None,
) -> dict:
    """Run `engine` on the position reached by `moves` (e.g. ["K10", "L9"])
    for `iterations` MCTS simulations, and return its parsed JSON search
    result (bestMove, topMoves, solvedStatus, etc.).

    `use_nn` adds `-N` (use the NN evaluator instead of the hand-crafted
    heuristic one). `min_root_visits` adds `-v <n>` (force every legal root
    move to get at least that many visits before normal PUCT refinement
    runs) - the NN levels pair this with a much lower `iterations` count
    than any heuristic level, since the NN's own policy makes a wide,
    shallow look stronger than a heuristic's narrow, deep one (see
    api/tasks/book.py's SEARCH_LEVEL_ITERATIONS/SEARCH_LEVEL_MIN_ROOT_VISITS).

    `top_n` adds `-t <n>` (how many ranked topMoves entries to report;
    engine default is 5). Only worth overriding when a caller genuinely
    needs every legal root move back - e.g. depth_search's own "Depth
    Solve" leaf-expansion (api/tasks/book.py), which requests every legal
    move regardless of whose turn it is at the leaf: an opponent-turn node
    needs them all as a real, exhaustive proof obligation, and an our-turn
    node needs the full list too so a board-symmetry collision among the
    top-ranked moves (see dedupe_symmetric_moves) can't silently shrink its
    own, smaller selection below what was intended.
    """
    position = " ".join(moves)
    cmd = [f"./{engine}", position, str(iterations), "-n", "-j"]
    if use_nn:
        cmd.append("-N")
    if min_root_visits:
        cmd += ["-v", str(min_root_visits)]
    if top_n is not None:
        cmd += ["-t", str(top_n)]
    result = subprocess.run(cmd, cwd=engine_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise EngineError(f"{engine} exited {result.returncode}: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise EngineError(f"{engine} produced invalid JSON: {e}") from e


def run_solve(
    moves: list[str],
    time_budget_seconds: float,
    engine: str = "solve",
    engine_dir: Path = ENGINE_DIR,
) -> dict:
    """Run the PNS proof-number solver (`solve`, apps/Solve.cpp) on the
    position reached by `moves` for up to `time_budget_seconds` of wall
    clock, and return its parsed JSON result: pnsStatus ("PROVEN"/
    "DISPROVEN"/"UNKNOWN"), solvedStatus (the same book_db "last mover"
    convention result["solvedStatus"] already uses elsewhere - "UNSOLVED"
    if the budget ran out inconclusive), attacker, nodesVisited,
    wallTimeSec, rootPhi/rootDelta, and principalVariation (only non-empty
    when pnsStatus is PROVEN) - see Solve.cpp's own -j handling for exactly
    what's in it, including why PROVEN/DISPROVEN don't map onto
    solvedStatus the way their names might suggest.
    """
    position = " ".join(moves)
    cmd = [f"./{engine}", position, "-t", str(time_budget_seconds), "-j"]
    result = subprocess.run(cmd, cwd=engine_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise EngineError(f"{engine} exited {result.returncode}: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise EngineError(f"{engine} produced invalid JSON: {e}") from e
