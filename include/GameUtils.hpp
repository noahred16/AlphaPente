#ifndef GAMEUTILS_HPP
#define GAMEUTILS_HPP

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

// Forward declarations
class PenteGame;
class MCTS;
class ParallelMCTS;
class GumbelSearch;
class Evaluator;

class GameUtils {
  public:
    // Move parsing/display
    static std::pair<int, int> parseMove(const char *move);
    static std::string displayMove(int x, int y);

    // Game string parsing - returns move strings only (filters out move numbers)
    static std::vector<std::string> parseGameString(const char *gameStr);

    // Board printing. highlightX/Y (if a cell on the board) is shown in reverse
    // video -- meant for the last move played. promising is a list of (x, y)
    // empty-cell coords shown as a ranked, colored move label (1-based index
    // into the list) instead of blank -- meant for candidate moves under
    // consideration. Plain ints rather than PenteGame::Move to avoid this
    // header needing a full (circular) PenteGame.hpp include.
    static void printBoard(const PenteGame &game, int highlightX = -1, int highlightY = -1,
                            const std::vector<std::pair<int, int>> &promising = {});
    static void printGameState(const PenteGame &game, int highlightX = -1, int highlightY = -1,
                                const std::vector<std::pair<int, int>> &promising = {});

    // Number formatting
    static std::string formatWithCommas(int value);

    // Search utilities - overloaded per engine type
    static void runSearchAndReport(MCTS &mcts, const PenteGame &game);
    static void runSearchAndReport(ParallelMCTS &mcts, const PenteGame &game);
    static void runSearchAndReport(GumbelSearch &mcts, const PenteGame &game);

    // Same as runSearchAndReport, but prints a single JSON object (mcts.toJSON())
    // to stdout instead of the human-readable stats/best-moves text. For scripted
    // consumption, e.g. running the search N times and aggregating across runs.
    static void runSearchAndReportJSON(MCTS &mcts, const PenteGame &game);
    // topN forwards straight to ParallelMCTS::toJSON's own topN (see its
    // doc comment) - the book builder's "Depth Solve" passes a value well
    // above any legal-move count here to make the JSON's topMoves list
    // exhaustive (every legal root move, not just the usual handful),
    // needed for both halves of its own leaf-expansion logic: an
    // opponent-turn leaf needs every reply as a real proof obligation, and
    // an our-turn leaf needs the full list too so a board-symmetry
    // collision among the top-ranked moves can't silently shrink its own
    // smaller selection below what was intended.
    static void runSearchAndReportJSON(ParallelMCTS &mcts, const PenteGame &game, int topN = 5);
    static void runSearchAndReportJSON(GumbelSearch &mcts, const PenteGame &game);

    // Interactive search loop - shared template; explicit instantiations for MCTS and ParallelMCTS
    template <typename MCTSType>
    static void interactiveSearchLoop(MCTSType &mcts, PenteGame game);

    // Interactive loop for GumbelSearch. Unlike MCTS/ParallelMCTS, a GumbelSearch
    // builds a fresh tree per move (no persistent subtree to reuse or undo) and
    // has no setConfig(), so this takes the pieces needed to construct a new
    // GumbelSearch with an updated simulation budget each time the user asks for
    // more, rather than a template over a stateful search object.
    static void interactiveSearchLoopGumbel(Evaluator *evaluator, int numSimulations, int maxConsideredActions,
                                             int numThreads, bool gumbelNoise, uint32_t seed, PenteGame game);

    // Read ARENA_SIZE_GB from env var or .env file; falls back to defaultGb if unset or invalid.
    static size_t arenaSizeFromEnv(size_t defaultGb = 8);

    // Read NUM_THREADS from env var or .env file; aborts if unset or invalid.
    static int numThreadsFromEnv();

    // PUCT exploration constant, scaled down as the game progresses: a wide-open
    // early/tactical position needs more exploitation-focused search to
    // concentrate a limited sim budget on forcing lines, vs. a settled late-game
    // position where broader exploration is cheaper to afford.
    static double explorationConstantForMoveCount(int moveCount);

    // Zobrist hash formatting: fixed-width lowercase hex, e.g. for -Z output
    // and JSON position identifiers. Matches what api/zobrist.py expects.
    static std::string hashToHex(uint64_t hash);

    // Looks for a manifest.json next to checkpointPath (same directory, as
    // written by training/model.py) and reads its "model": {"channels",
    // "res_blocks"} fields. Lets callers default the NN architecture flags
    // to whatever the checkpoint was actually trained with instead of
    // requiring -c/-r to be passed by hand and kept in sync. Returns false,
    // leaving outChannels/outResBlocks untouched, if no manifest.json is
    // found there or it's missing either field.
    static bool nnArchFromManifest(const std::string &checkpointPath, int &outChannels, int &outResBlocks);
};

#endif // GAMEUTILS_HPP
