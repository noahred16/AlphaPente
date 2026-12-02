#include "GameUtils.hpp"
#include "GumbelMCTS.hpp"
#include "MCTS.hpp"
#include "ParallelMCTS.hpp"
#include "PenteGame.hpp"
#include "Profiler.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <csignal>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace {

struct CrashContext {
    MCTS *mcts = nullptr;
    std::chrono::high_resolution_clock::time_point wallStart;
    std::clock_t cpuStart = 0;
    bool active = false;
} g_crashCtx;

struct ParallelCrashContext {
    ParallelMCTS *mcts = nullptr;
    std::chrono::high_resolution_clock::time_point wallStart;
    bool active = false;
} g_parallelCrashCtx;

void printCrashSummary() {
    if (!g_crashCtx.active || !g_crashCtx.mcts) return;
    auto wallEnd = std::chrono::high_resolution_clock::now();
    double wallElapsed = std::chrono::duration<double>(wallEnd - g_crashCtx.wallStart).count();
    double cpuElapsed = static_cast<double>(std::clock() - g_crashCtx.cpuStart) / CLOCKS_PER_SEC;
    g_crashCtx.mcts->printStats(wallElapsed, cpuElapsed);
    g_crashCtx.mcts->printBestMoves(5);
    PenteGame::Move best = g_crashCtx.mcts->getBestMove();
    std::string bestStr = GameUtils::displayMove(best.x, best.y);
    std::cout << "MCTS selected move: " << bestStr << std::endl;
}

void crashSignalHandler(int sig) {
    const char *msg = "\n[Signal] Printing search summary before exit:\n";
    if (write(STDERR_FILENO, msg, 48) < 0) {}  // best-effort, ignore errors in signal handler
    printCrashSummary();
    signal(sig, SIG_DFL);
    raise(sig);
}

void printParallelCrashSummary() {
    if (!g_parallelCrashCtx.active || !g_parallelCrashCtx.mcts) return;
    auto wallEnd = std::chrono::high_resolution_clock::now();
    double wallElapsed = std::chrono::duration<double>(wallEnd - g_parallelCrashCtx.wallStart).count();
    g_parallelCrashCtx.mcts->stopWorkerThreads();
    g_parallelCrashCtx.mcts->stopEvalThreads();
    g_parallelCrashCtx.mcts->printStats(wallElapsed);
    g_parallelCrashCtx.mcts->printBestMoves(5);
    PenteGame::Move best = g_parallelCrashCtx.mcts->getBestMove();
    std::cout << "MCTS selected move: " << GameUtils::displayMove(best.x, best.y) << std::endl;
}

void parallelCrashSignalHandler(int sig) {
    const char *msg = "\n[Signal] Printing search summary before exit:\n";
    if (write(STDERR_FILENO, msg, 48) < 0) {}
    printParallelCrashSummary();
    signal(sig, SIG_DFL);
    raise(sig);
}

} // namespace

static size_t parseGbValue(const char *val) {
    size_t gb = static_cast<size_t>(std::atoll(val));
    return gb > 0 ? gb * 1024ULL * 1024 * 1024 : 0;
}

static const char *readKeyFromDotEnv(const std::string &key, std::string &out) {
    for (const char *path : {".env", "../.env"}) {
        std::ifstream f(path);
        if (!f) continue;
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind(key, 0) == 0 && line.size() > key.size()) {
                out = line.substr(key.size());
                return out.c_str();
            }
        }
    }
    return nullptr;
}

static size_t readFromDotEnv() {
    std::string val;
    const char *p = readKeyFromDotEnv("ARENA_SIZE_GB=", val);
    if (p) {
        size_t bytes = parseGbValue(p);
        if (bytes > 0) return bytes;
    }
    return 0;
}

int GameUtils::numThreadsFromEnv() {
    const char *val = std::getenv("NUM_THREADS");
    if (val && std::strlen(val) > 0) {
        int n = std::atoi(val);
        if (n > 0) return n;
    }
    std::string buf;
    const char *p = readKeyFromDotEnv("NUM_THREADS=", buf);
    if (p) {
        int n = std::atoi(p);
        if (n > 0) return n;
    }
    std::cerr << "Error: NUM_THREADS not set. Add it to .env or set the environment variable.\n";
    std::exit(1);
}

double GameUtils::explorationConstantForMoveCount(int moveCount) {
    return moveCount <= 10 ? 2.5 : moveCount <= 18 ? 1.8 : 1.414;
}

std::string GameUtils::hashToHex(uint64_t hash) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << hash;
    return oss.str();
}

// Scans raw JSON text for "key": <int> and returns the int. No JSON library
// is used anywhere else in this codebase, so this matches house style rather
// than pulling one in for two known, flat integer fields.
static bool readJsonIntField(const std::string &content, const std::string &key, int &out) {
    size_t pos = content.find("\"" + key + "\"");
    if (pos == std::string::npos) return false;
    pos = content.find(':', pos);
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < content.size() && std::isspace(static_cast<unsigned char>(content[pos]))) pos++;
    size_t start = pos;
    while (pos < content.size() && std::isdigit(static_cast<unsigned char>(content[pos]))) pos++;
    if (pos == start) return false;
    out = std::atoi(content.substr(start, pos - start).c_str());
    return true;
}

bool GameUtils::nnArchFromManifest(const std::string &checkpointPath, int &outChannels, int &outResBlocks) {
    std::filesystem::path manifestPath = std::filesystem::path(checkpointPath).parent_path() / "manifest.json";
    std::ifstream f(manifestPath);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    std::string content = ss.str();

    int channels = 0, resBlocks = 0;
    if (!readJsonIntField(content, "channels", channels)) return false;
    if (!readJsonIntField(content, "res_blocks", resBlocks)) return false;
    outChannels = channels;
    outResBlocks = resBlocks;
    return true;
}

size_t GameUtils::arenaSizeFromEnv(size_t defaultGb) {
    const char *val = std::getenv("ARENA_SIZE_GB");
    if (val && std::strlen(val) > 0) {
        size_t bytes = parseGbValue(val);
        if (bytes > 0) return bytes;
    }
    size_t bytes = readFromDotEnv();
    if (bytes > 0) return bytes;
    return defaultGb * 1024ULL * 1024 * 1024;
}

std::pair<int, int> GameUtils::parseMove(const char *move) {
    if (strlen(move) < 2) {
        return {-1, -1};
    }

    char colChar = move[0];
    if (colChar >= 'I') {
        colChar--; // Skip 'I'
    }
    int x = colChar - 'A';

    int y = std::atoi(move + 1) - 1;

    return {x, y};
}

std::string GameUtils::displayMove(int x, int y) {
    char colChar = 'A' + x;
    if (colChar >= 'I') {
        colChar++; // Skip 'I'
    }
    return std::string(1, colChar) + std::to_string(y + 1);
}

std::vector<std::string> GameUtils::parseGameString(const char *gameStr) {
    std::vector<std::string> moves;
    char *gameDataCopy = strdup(gameStr);
    char *token = std::strtok(gameDataCopy, " \t\n\r");

    while (token != nullptr) {
        // Skip move numbers (e.g. "1.", "2.", "1", "2") and dash separators (e.g. "-")
        bool isMoveNumber = std::isdigit((unsigned char)token[0]);
        bool isDash = std::strcmp(token, "-") == 0;
        if (!isMoveNumber && !isDash) {
            moves.push_back(std::string(token));
        }
        token = std::strtok(nullptr, " \t\n\r");
    }
    free(gameDataCopy);

    return moves;
}

void GameUtils::printBoard(const PenteGame &game, int highlightX, int highlightY,
                            const std::vector<std::pair<int, int>> &promising) {
    const auto &legalMoves = game.getLegalMoves();

    // Only print the configured play area, not the full physical BOARD_SIZE grid
    // it's centered within -- a -B 5 board would otherwise still render as 19x19
    // of mostly unusable border cells. minIdx()/maxIdx() aren't public, so mirror
    // their formula here from the (public) boardSize config.
    int lo = (PenteGame::BOARD_SIZE - game.getConfig().boardSize) / 2;
    int hi = PenteGame::BOARD_SIZE - lo;

    // Helper to handle skipping 'I'
    auto getColChar = [](int x) {
        char c = (char)('A' + x);
        return (c >= 'I') ? (char)(c + 1) : c;
    };

    std::cout << "   ";
    for (int x = lo; x < hi; x++) {
        std::cout << getColChar(x) << " ";
    }
    std::cout << "\n";

    for (int y = hi - 1; y >= lo; y--) {
        std::cout << (y < 9 ? " " : "") << (y + 1) << " ";
        for (int x = lo; x < hi; x++) {
            PenteGame::Player stone = game.getStoneAt(x, y);
            bool isHighlight = (x == highlightX && y == highlightY);
            if (stone == PenteGame::BLACK) {
                // Red background for the last move -- doesn't touch the glyph's own
                // color, so black-vs-white stone shape stays exactly as readable.
                std::cout << (isHighlight ? "\033[41m\u25CB \033[0m" : "\u25CB "); // White circle for Black stones
            } else if (stone == PenteGame::WHITE) {
                std::cout << (isHighlight ? "\033[41m\u25CF \033[0m" : "\u25CF "); // Black circle for White stones
            } else {
                int rank = -1;
                for (size_t i = 0; i < promising.size(); i++) {
                    if (promising[i].first == x && promising[i].second == y) {
                        rank = static_cast<int>(i) + 1;
                        break;
                    }
                }
                if (rank > 0) {
                    std::string label = std::to_string(rank);
                    if (label.size() < 2) label += " ";
                    std::cout << "\033[1;33m" << label << "\033[0m"; // bold yellow rank label
                } else {
                    bool isLegal = false;
                    for (const auto &move : legalMoves) {
                        if (move.x == x && move.y == y) {
                            isLegal = true;
                            break;
                        }
                    }
                    std::cout << (isLegal ? "  " : "\u00B7 ");
                }
            }
        }
        std::cout << (y + 1) << "\n";
    }

    std::cout << "   ";
    for (int x = lo; x < hi; x++) {
        std::cout << getColChar(x) << " ";
    }
    std::cout << "\n";
}

void GameUtils::printGameState(const PenteGame &game, int highlightX, int highlightY,
                                const std::vector<std::pair<int, int>> &promising) {
    printBoard(game, highlightX, highlightY, promising);

    const PenteGame::Config &config = game.getConfig();

    if (config.capturesEnabled) {
        std::cout << game.getBlackCaptures() << "/" << config.capturesToWin << " Black \u25CB, "
                  << game.getWhiteCaptures() << "/" << config.capturesToWin << " White \u25CF, ";
    }

    std::cout << "Current player: " << (game.getCurrentPlayer() == PenteGame::BLACK ? "Black" : "White") << "\n";
}

std::string GameUtils::formatWithCommas(int value) {
    std::string num = std::to_string(value);
    std::string result;
    int count = 0;
    for (int i = num.length() - 1; i >= 0; --i) {
        if (count > 0 && count % 3 == 0)
            result = ',' + result;
        result = num[i] + result;
        ++count;
    }
    return result;
}

void GameUtils::runSearchAndReport(ParallelMCTS &mcts, const PenteGame &game) {
    auto wallStart = std::chrono::high_resolution_clock::now();

    g_parallelCrashCtx = {&mcts, wallStart, true};
    signal(SIGTERM, parallelCrashSignalHandler);
    signal(SIGINT,  parallelCrashSignalHandler);

    PenteGame::Move bestMove = mcts.search(game);

    signal(SIGTERM, SIG_DFL);
    signal(SIGINT,  SIG_DFL);
    g_parallelCrashCtx.active = false;

    auto wallEnd = std::chrono::high_resolution_clock::now();
    double wallElapsed = std::chrono::duration<double>(wallEnd - wallStart).count();

    mcts.printStats(wallElapsed);
    mcts.printBestMoves(5);
    std::cout << "MCTS selected move: " << displayMove(bestMove.x, bestMove.y) << std::endl;
    std::cout << '\a' << std::flush;
}

void GameUtils::runSearchAndReport(MCTS &mcts, const PenteGame &game) {
    auto wallStart = std::chrono::high_resolution_clock::now();
    std::clock_t cpuStart = std::clock();

    g_crashCtx = {&mcts, wallStart, cpuStart, true};
    signal(SIGTERM, crashSignalHandler);
    signal(SIGABRT, crashSignalHandler);
    signal(SIGSEGV, crashSignalHandler);

    try {
        mcts.search(game);
    } catch (const std::exception &e) {
        std::cerr << "\nSearch interrupted: " << e.what() << "\n";
    }

    signal(SIGTERM, SIG_DFL);
    signal(SIGABRT, SIG_DFL);
    signal(SIGSEGV, SIG_DFL);
    g_crashCtx.active = false;

    std::clock_t cpuEnd = std::clock();
    auto wallEnd = std::chrono::high_resolution_clock::now();

    double wallElapsed = std::chrono::duration<double>(wallEnd - wallStart).count();
    double cpuElapsed = static_cast<double>(cpuEnd - cpuStart) / CLOCKS_PER_SEC;

    mcts.printStats(wallElapsed, cpuElapsed);
    mcts.printBestMoves(5);
    PenteGame::Move bestMove = mcts.getBestMove();
    std::string bestMoveStr = displayMove(bestMove.x, bestMove.y);
    std::cout << "MCTS selected move: " << bestMoveStr << std::endl;
    std::cout << '\a' << std::flush;
}

void GameUtils::runSearchAndReportJSON(ParallelMCTS &mcts, const PenteGame &game, int topN) {
    auto wallStart = std::chrono::high_resolution_clock::now();

    g_parallelCrashCtx = {&mcts, wallStart, true};
    signal(SIGTERM, parallelCrashSignalHandler);
    signal(SIGINT,  parallelCrashSignalHandler);

    mcts.search(game);

    signal(SIGTERM, SIG_DFL);
    signal(SIGINT,  SIG_DFL);
    g_parallelCrashCtx.active = false;

    auto wallEnd = std::chrono::high_resolution_clock::now();
    double wallElapsed = std::chrono::duration<double>(wallEnd - wallStart).count();

    std::cout << mcts.toJSON(wallElapsed, topN) << std::endl;
}

void GameUtils::runSearchAndReportJSON(MCTS &mcts, const PenteGame &game) {
    auto wallStart = std::chrono::high_resolution_clock::now();
    std::clock_t cpuStart = std::clock();

    g_crashCtx = {&mcts, wallStart, cpuStart, true};
    signal(SIGTERM, crashSignalHandler);
    signal(SIGABRT, crashSignalHandler);
    signal(SIGSEGV, crashSignalHandler);

    try {
        mcts.search(game);
    } catch (const std::exception &e) {
        std::cerr << "\nSearch interrupted: " << e.what() << "\n";
    }

    signal(SIGTERM, SIG_DFL);
    signal(SIGABRT, SIG_DFL);
    signal(SIGSEGV, SIG_DFL);
    g_crashCtx.active = false;

    std::clock_t cpuEnd = std::clock();
    auto wallEnd = std::chrono::high_resolution_clock::now();

    double wallElapsed = std::chrono::duration<double>(wallEnd - wallStart).count();
    double cpuElapsed = static_cast<double>(cpuEnd - cpuStart) / CLOCKS_PER_SEC;

    std::cout << mcts.toJSON(wallElapsed, cpuElapsed) << std::endl;
}

void GameUtils::runSearchAndReport(GumbelSearch &mcts, const PenteGame &game) {
    auto wallStart = std::chrono::high_resolution_clock::now();

    GumbelTree::Result result = mcts.search(game);

    auto wallEnd = std::chrono::high_resolution_clock::now();
    double wallElapsed = std::chrono::duration<double>(wallEnd - wallStart).count();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Simulations: " << result.simulations << "  Wall time: " << std::setprecision(2)
               << wallElapsed << "s  Value: " << std::setprecision(4) << result.improvedValue
               << " (raw " << result.rootValue << ")"
               << "  Solved: " << (result.solved ? "yes" : "no") << std::endl;

    std::vector<int> order(result.moves.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return result.visits[a] > result.visits[b]; });

    // Q is each child's own backed-up value, from the perspective of whoever's
    // actually on move here -- label it with their color rather than a fixed
    // "white"/"black" the way a hand-worked example would.
    std::string mover = game.getCurrentPlayer() == PenteGame::BLACK ? "Black" : "White";
    std::cout << "  " << std::left << std::setw(7) << "Move" << std::right << std::setw(9) << "Prior"
               << std::setw(13) << "Considered?" << std::setw(9) << "Visits" << std::setw(16) << ("Q (" + mover + ")")
               << std::setw(9) << "\xcf\x80\xe2\x80\xb2" << std::endl; // UTF-8 for "π′"
    auto fmt4 = [](float v) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4) << v;
        return ss.str();
    };
    int topN = std::min<int>(5, static_cast<int>(order.size()));
    for (int i = 0; i < topN; i++) {
        int idx = order[i];
        bool considered = result.visits[idx] > 0;
        std::cout << "  " << std::left << std::setw(7) << displayMove(result.moves[idx].x, result.moves[idx].y)
                   << std::right << std::setw(9) << result.prior[idx]
                   << std::setw(13) << (considered ? "yes" : "no")
                   << std::setw(9) << result.visits[idx]
                   << std::setw(16) << (considered ? fmt4(result.q[idx]) : std::string("(mixed value)"))
                   << std::setw(9) << result.improvedPolicy[idx] << std::endl;
    }

    if (result.move.x != PenteGame::Move::INVALID)
        std::cout << "MCTS selected move: " << displayMove(result.move.x, result.move.y) << std::endl;
    else
        std::cout << "MCTS selected move: (none)" << std::endl;
    std::cout << '\a' << std::flush;
}

void GameUtils::runSearchAndReportJSON(GumbelSearch &mcts, const PenteGame &game) {
    auto wallStart = std::chrono::high_resolution_clock::now();

    GumbelTree::Result result = mcts.search(game);

    auto wallEnd = std::chrono::high_resolution_clock::now();
    double wallElapsed = std::chrono::duration<double>(wallEnd - wallStart).count();

    std::vector<int> order(result.moves.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return result.visits[a] > result.visits[b]; });

    std::ostringstream out;
    out << std::fixed << std::setprecision(4);
    out << "{";
    out << "\"simulations\":" << result.simulations << ",";
    out << "\"wallTimeSec\":" << wallElapsed << ",";
    out << "\"batchCalls\":" << mcts.lastBatchCalls() << ",";
    out << "\"leavesEvaluated\":" << mcts.lastLeavesEvaluated() << ",";
    out << "\"solved\":" << (result.solved ? "true" : "false") << ",";
    out << "\"value\":" << result.improvedValue << ",";
    out << "\"rawRootValue\":" << result.rootValue << ",";
    if (result.move.x != PenteGame::Move::INVALID)
        out << "\"bestMove\":\"" << displayMove(result.move.x, result.move.y) << "\",";
    else
        out << "\"bestMove\":null,";

    out << "\"topMoves\":[";
    int topN = std::min<int>(5, static_cast<int>(order.size()));
    for (int i = 0; i < topN; i++) {
        int idx = order[i];
        bool considered = result.visits[idx] > 0;
        out << (i == 0 ? "" : ",") << "{";
        out << "\"move\":\"" << displayMove(result.moves[idx].x, result.moves[idx].y) << "\",";
        out << "\"prior\":" << result.prior[idx] << ",";
        out << "\"considered\":" << (considered ? "true" : "false") << ",";
        out << "\"visits\":" << result.visits[idx] << ",";
        if (considered)
            out << "\"q\":" << result.q[idx] << ",";
        else
            out << "\"q\":null,";
        out << "\"policy\":" << result.improvedPolicy[idx];
        out << "}";
    }
    out << "]";
    out << "}";
    std::cout << out.str() << std::endl;
}

void GameUtils::interactiveSearchLoopGumbel(Evaluator *evaluator, int numSimulations, int maxConsideredActions,
                                             int numThreads, bool gumbelNoise, uint32_t seed, PenteGame game) {
    GumbelSearch::Config config;
    config.tree.maxConsideredActions = maxConsideredActions;
    config.tree.gumbelNoise = gumbelNoise;
    config.tree.seed = seed;
    config.numThreads = numThreads;

    auto runOnce = [&](int sims) {
        config.tree.numSimulations = sims;
        GumbelSearch mcts(config, evaluator);
        runSearchAndReport(mcts, game);
    };

    runOnce(numSimulations);
    Profiler::instance().printReport();

    int iterationsToAdd = numSimulations;
    std::vector<PenteGame> gameHistory;

    while (iterationsToAdd > 0) {
        std::cout << "\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n";
        std::cout << "Enter iterations (0 to quit, 1-9 for millions, enter for default "
                  << formatWithCommas(iterationsToAdd) << "), move (e.g. K10), or -1 to undo: ";
        std::cout << "\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n";

        std::string input;
        std::getline(std::cin, input);

        if (input.empty()) {
            // Default: run more iterations
        } else if (std::isalpha(input[0])) {
            auto [mx, my] = parseMove(input.c_str());
            if (mx < 0 || my < 0 || !game.isLegalMove(mx, my)) {
                std::cout << "Invalid or illegal move: " << input << std::endl;
                continue;
            }
            gameHistory.push_back(game);
            PenteGame::Move move(mx, my);
            game.makeMove(mx, my);
            // No persistent tree to carry over -- every GumbelSearch starts fresh.
            std::cout << "Played " << input << "." << std::endl;
            printGameState(game, move.x, move.y);
        } else {
            try {
                int val = std::stoi(input);
                if (val == -1) {
                    if (!gameHistory.empty()) {
                        game = gameHistory.back();
                        gameHistory.pop_back();
                        std::cout << "Undid last move." << std::endl;
                        PenteGame::Move lastMove = game.getLastMove();
                        printGameState(game, lastMove.x, lastMove.y);
                    } else {
                        std::cout << "Nothing to undo." << std::endl;
                    }
                    continue;
                } else if (val >= 1 && val <= 9) {
                    iterationsToAdd = val * 1000000;
                } else {
                    iterationsToAdd = val;
                }
            } catch (const std::invalid_argument &) {
                std::cout << "Invalid input." << std::endl;
                continue;
            }
        }

        if (iterationsToAdd <= 0)
            break;

        std::cout << "RUNNING SEARCH with " << formatWithCommas(iterationsToAdd) << " iterations..." << std::endl;
        runOnce(iterationsToAdd);
    }
}

template <typename MCTSType>
void GameUtils::interactiveSearchLoop(MCTSType &mcts, PenteGame game) {
    runSearchAndReport(mcts, game);

    Profiler::instance().printReport();

    int iterationsToAdd = mcts.getConfig().maxIterations;
    std::vector<PenteGame> gameHistory;

    while (iterationsToAdd > 0) {
        std::cout << "\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n";
        std::cout << "Enter iterations (0 to quit, 1-9 for millions, enter for default "
                  << formatWithCommas(iterationsToAdd) << "), move (e.g. K10), or -1 to undo: ";
        std::cout << "\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n";

        std::string input;
        std::getline(std::cin, input);

        if (input.empty()) {
            // Default: run more iterations
        } else if (std::isalpha(input[0])) {
            // Input looks like a move
            auto [mx, my] = parseMove(input.c_str());
            if (mx < 0 || my < 0 || !game.isLegalMove(mx, my)) {
                std::cout << "Invalid or illegal move: " << input << std::endl;
                continue;
            }
            gameHistory.push_back(game);
            PenteGame::Move move(mx, my);
            game.makeMove(mx, my);
            mcts.reuseSubtree(move);
            std::cout << "Played " << input << ", reusing subtree." << std::endl;
            printGameState(game, move.x, move.y);
        } else {
            try {
                int val = std::stoi(input);
                if (val == -1) {
                    if (mcts.undoSubtree() && !gameHistory.empty()) {
                        game = gameHistory.back();
                        gameHistory.pop_back();
                        std::cout << "Undid last move." << std::endl;
                        PenteGame::Move lastMove = game.getLastMove();
                        printGameState(game, lastMove.x, lastMove.y);
                    } else {
                        std::cout << "Nothing to undo." << std::endl;
                    }
                    continue;
                } else if (val >= 1 && val <= 9) {
                    iterationsToAdd = val * 1000000;
                } else {
                    iterationsToAdd = val;
                }
            } catch (const std::invalid_argument &) {
                std::cout << "Invalid input." << std::endl;
                continue;
            }
        }

        if (iterationsToAdd <= 0)
            break;

        std::cout << "RUNNING SEARCH with " << formatWithCommas(iterationsToAdd) << " iterations..." << std::endl;

        auto config = mcts.getConfig();
        config.maxIterations = iterationsToAdd;
        mcts.setConfig(config);
        runSearchAndReport(mcts, game);
    }
}

// Explicit instantiations so the template body can live in the .cpp file.
template void GameUtils::interactiveSearchLoop<MCTS>(MCTS &, PenteGame);
template void GameUtils::interactiveSearchLoop<ParallelMCTS>(ParallelMCTS &, PenteGame);
