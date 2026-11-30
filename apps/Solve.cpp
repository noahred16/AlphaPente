#include "GameUtils.hpp"
#include "PNS.hpp"
#include "PenteGame.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <unistd.h>

// How to run: ./solve "1. K10 L9 2. N10" [-t seconds] [-n maxNodes] [-B boardSize] [-o numOffsets]
int main(int argc, char *argv[]) {
    double timeBudgetSeconds = 10.0;
    uint64_t maxNodes = 0;
    int boardSize = 19;
    int numOffsets = 16;

    int opt;
    while ((opt = getopt(argc, argv, "t:n:B:o:h")) != -1) {
        if (opt == 't') timeBudgetSeconds = std::atof(optarg);
        else if (opt == 'n') maxNodes = std::strtoull(optarg, nullptr, 10);
        else if (opt == 'B') boardSize = std::max(1, std::min(19, std::atoi(optarg)));
        else if (opt == 'o') numOffsets = std::atoi(optarg);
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
                "  -h              Show this help\n";
            return 0;
        }
    }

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

    std::cout << "Parsed moves: ";
    for (const auto &m : moves) std::cout << m << " ";
    std::cout << std::endl;

    PenteGame::Move lastMove = game.getLastMove();
    GameUtils::printGameState(game, lastMove.x, lastMove.y);

    const char *attackerName = game.getCurrentPlayer() == PenteGame::BLACK ? "Black" : "White";
    std::cout << "Solving for " << attackerName << " to move, time budget " << timeBudgetSeconds << "s";
    if (maxNodes) std::cout << ", node cap " << maxNodes;
    std::cout << "...\n" << std::flush;

    PNS::Config pnsConfig;
    pnsConfig.timeBudgetSeconds = timeBudgetSeconds;
    pnsConfig.maxNodes = maxNodes;
    PNS solver(pnsConfig);
    PNS::Result result = solver.solve(game);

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
