#include "Evaluator.hpp"
#include "GameUtils.hpp"
#include "PNS.hpp"
#include "PenteGame.hpp"
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unistd.h>

// How to run: ./solve "1. K10 L9 2. N10" [-t seconds] [-n maxNodes] [-B boardSize] [-o numOffsets] [-j]
int main(int argc, char *argv[]) {
    double timeBudgetSeconds = 10.0;
    uint64_t maxNodes = 0;
    int boardSize = 19;
    int numOffsets = 24;
    bool jsonOutput = false;

    int opt;
    while ((opt = getopt(argc, argv, "t:n:B:o:jh")) != -1) {
        if (opt == 't') timeBudgetSeconds = std::atof(optarg);
        else if (opt == 'n') maxNodes = std::strtoull(optarg, nullptr, 10);
        else if (opt == 'B') boardSize = std::max(1, std::min(19, std::atoi(optarg)));
        else if (opt == 'o') numOffsets = std::atoi(optarg);
        else if (opt == 'j') jsonOutput = true;
        else if (opt == 'h') {
            std::cout <<
                "Usage: solve [options] [\"move string\"]\n"
                "\n"
                "  \"move string\"   PGN-style moves, e.g. \"1. K10 L9 2. N10\"\n"
                "                  (default: a short sample opening)\n"
                "\n"
                "Options:\n"
                "  -t <seconds>    Time budget (default: 10, <= 0 = unlimited)\n"
                "  -n <count>      Max nodes visited, 0 = unlimited (default: 0)\n"
                "  -B <size>       Board size, NxN centered board (default: 19)\n"
                "  -o <n>          Number of move offsets for move generation (default: 16)\n"
                "  -j              Print one JSON object (status/nodes/PV) instead of\n"
                "                   human-readable text\n"
                "  -h              Show this help\n";
            return 0;
        }
    }

    bool quiet = jsonOutput;

    const char *defaultGame = "1. K10 L9 2. N10";
    const char *gameDataStr = optind < argc ? argv[optind] : defaultGame;
    std::vector<std::string> moves = GameUtils::parseGameString(gameDataStr);

    PenteGame::Config config = PenteGame::Config::pente();
    config.boardSize = boardSize;
    config.numOffsets = numOffsets;
    if (boardSize < 7 && config.tournamentRule) {
        // Tournament rule is a fixed distance-3 ring around center; it doesn't fit on a board this small.
        config.tournamentRule = false;
    }

    PenteGame game(config);
    game.reset();
    for (const auto &moveStr : moves) game.makeMove(moveStr.c_str());

    if (!quiet) {
        std::cout << "Parsed moves: ";
        for (const auto &m : moves) std::cout << m << " ";
        std::cout << std::endl;

        PenteGame::Move lastMove = game.getLastMove();
        GameUtils::printGameState(game, lastMove.x, lastMove.y);
    }

    const char *attackerName = game.getCurrentPlayer() == PenteGame::BLACK ? "Black" : "White";
    if (!quiet) {
        std::cout << "Solving for " << attackerName << " to move, time budget " << timeBudgetSeconds << "s";
        if (maxNodes) std::cout << ", node cap " << maxNodes;
        std::cout << "...\n" << std::flush;
    }

    // Orders each node's untried moves by the same hand-crafted pattern
    // scoring (captures, open threes, blocked threats, ...) HeuristicEvaluator
    // already provides for MCTS - see PNS::Config::evaluator's own comment.
    HeuristicEvaluator moveOrderingEvaluator;

    PNS::Config pnsConfig;
    pnsConfig.timeBudgetSeconds = timeBudgetSeconds;
    pnsConfig.maxNodes = maxNodes;
    pnsConfig.evaluator = &moveOrderingEvaluator;
    PNS solver(pnsConfig);
    PNS::Result result = solver.solve(game);

    // PNS proves/disproves whether the ATTACKER (whoever is to move at the
    // root) can force a win - PROVEN means they can, DISPROVEN means they
    // can't (best case against correct defense is a draw or a loss - see
    // PNS::Status's own comment in PNS.hpp, the "weird verbiage" to watch
    // for: DISPROVEN does NOT mean "proven to lose", just "not proven to
    // win"). book_db's own solvedStatus convention (see
    // BookBuilderArchitecture.md's "sign convention" section, and
    // ParallelMCTS::backpropagate's identical convention) is from the
    // perspective of whoever just moved INTO the position - the opposite
    // side from the attacker - so the mapping flips: attacker forcing a win
    // is bad for whoever just moved here (SOLVED_LOSS), and attacker failing
    // to force a win is good for them (SOLVED_WIN). Doing this translation
    // here, at the engine boundary, keeps result["solvedStatus"] meaning the
    // exact same thing regardless of whether an MCTS search or this solver
    // produced it - callers (e.g. api/kv_store.py's compute_book_solved_status)
    // never need to know which one did.
    const char *solvedStatusJSON = result.status == PNS::Status::PROVEN    ? "SOLVED_LOSS"
                                    : result.status == PNS::Status::DISPROVEN ? "SOLVED_WIN"
                                                                               : "UNSOLVED";

    if (jsonOutput) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(4);
        out << "{";
        out << "\"pnsStatus\":\"" << (result.status == PNS::Status::PROVEN    ? "PROVEN"
                                       : result.status == PNS::Status::DISPROVEN ? "DISPROVEN"
                                                                                  : "UNKNOWN")
            << "\",";
        out << "\"solvedStatus\":\"" << solvedStatusJSON << "\",";
        out << "\"attacker\":\"" << attackerName << "\",";
        out << "\"nodesVisited\":" << result.nodesVisited << ",";
        out << "\"wallTimeSec\":" << result.elapsedSeconds << ",";
        out << "\"rootPhi\":" << result.rootPhi << ",";
        out << "\"rootDelta\":" << result.rootDelta << ",";
        out << "\"principalVariation\":[";
        for (size_t i = 0; i < result.principalVariation.size(); i++) {
            const auto &mv = result.principalVariation[i];
            out << (i == 0 ? "" : ",") << "\"" << GameUtils::displayMove(mv.x, mv.y) << "\"";
        }
        out << "]";
        out << "}";
        std::cout << out.str() << std::endl;
        return 0;
    }

    std::cout << "\n";
    switch (result.status) {
    case PNS::Status::PROVEN:
        std::cout << attackerName << " can force a win.\n";
        break;
    case PNS::Status::DISPROVEN:
        std::cout << attackerName << " cannot force a win (best case against correct defense is a draw or loss).\n";
        break;
    case PNS::Status::UNKNOWN:
        std::cout << "Inconclusive within budget (phi=" << result.rootPhi << ", delta=" << result.rootDelta
                   << ").\n";
        break;
    }

    double nodesPerSec = result.nodesVisited / std::max(result.elapsedSeconds, 1e-9);
    std::cout << "Nodes visited: " << result.nodesVisited << "  (" << static_cast<uint64_t>(nodesPerSec)
               << " nodes/sec)\n";
    std::cout << "Elapsed: " << result.elapsedSeconds << "s\n";

    if (result.status == PNS::Status::PROVEN && !result.principalVariation.empty()) {
        std::cout << "Forced line: ";
        for (const auto &mv : result.principalVariation) {
            std::cout << GameUtils::displayMove(mv.x, mv.y) << " ";
        }
        std::cout << "\n";
    }

    return 0;
}
