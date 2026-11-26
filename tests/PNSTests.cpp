#include "doctest.h"
#include "PNS.hpp"
#include "PenteGame.hpp"

namespace {
// Keep the store tiny in tests - these positions are small enough that a
// default-sized (hundreds of MB) store would just be wasted allocation/clear time.
PNS::Config smallConfig() {
    PNS::Config cfg;
    cfg.numBuckets = 1 << 14;
    return cfg;
}
} // namespace

TEST_CASE("PNS proves a forced win when an open four is already on the board") {
    PenteGame game;
    game.reset();

    // Black: four in a row at (5,9)-(8,9), both ends (4,9) and (9,9) open.
    // White stones are unrelated filler, placed only to keep turn order correct
    // and end with Black to move.
    game.makeMove(5, 9);  // Black
    game.makeMove(0, 0);  // White filler
    game.makeMove(6, 9);  // Black
    game.makeMove(0, 1);  // White filler
    game.makeMove(7, 9);  // Black
    game.makeMove(0, 2);  // White filler
    game.makeMove(8, 9);  // Black
    game.makeMove(0, 3);  // White filler

    REQUIRE(game.getCurrentPlayer() == PenteGame::BLACK);
    REQUIRE_FALSE(game.isGameOver());

    PNS solver(smallConfig());
    PNS::Result result = solver.solve(game);

    CHECK(result.status == PNS::Status::PROVEN);
    CHECK(result.rootPhi == 0);
    CHECK(result.attacker == PenteGame::BLACK);
    REQUIRE(result.principalVariation.size() == 1);
    const auto &mv = result.principalVariation[0];
    bool completesFive = (mv.x == 4 && mv.y == 9) || (mv.x == 9 && mv.y == 9);
    CHECK(completesFive);
}

TEST_CASE("PNS disproves a position with no legal moves (draw)") {
    // A boardSize of 1 means only the physical center cell is in the logical
    // play area, so after Black's forced opening move there are zero legal
    // moves left for White - an immediate draw at the root.
    PenteGame::Config config = PenteGame::Config::pente();
    config.boardSize = 1;
    config.tournamentRule = false;
    PenteGame game(config);
    game.reset();

    game.makeMove(9, 9); // Black's only legal move
    REQUIRE(game.getCurrentPlayer() == PenteGame::WHITE);
    REQUIRE(game.getLegalMoves().empty());
    REQUIRE_FALSE(game.isGameOver());

    PNS solver(smallConfig());
    PNS::Result result = solver.solve(game);

    CHECK(result.status == PNS::Status::DISPROVEN);
    CHECK(result.nodesVisited == 1);
    CHECK(result.rootDelta == 0);
    CHECK(result.attacker == PenteGame::WHITE);
}

TEST_CASE("PNS handles a single-legal-move root without crashing") {
    // A fresh game has exactly one legal move (the forced center opening),
    // exercising the delta2 == INF ("no other sibling") path in mid().
    PenteGame game;
    game.reset();
    REQUIRE(game.getLegalMoves().size() == 1);

    PNS::Config cfg = smallConfig();
    cfg.timeBudgetSeconds = 0; // rely on the node cap instead of a wall-clock race
    cfg.maxNodes = 200;
    PNS solver(cfg);
    PNS::Result result = solver.solve(game);

    CHECK(result.nodesVisited >= 1);
    CHECK(result.nodesVisited <= 200);
    CHECK(result.attacker == PenteGame::BLACK);
}

TEST_CASE("PNS disproves any attacker when five-in-a-row is geometrically impossible") {
    // On a 3x3 board, no line of 5 ever fits, and captures are disabled (gomoku
    // rules), so the game is always a forced draw regardless of how it's played.
    // Correct play should disprove a forced win for whichever side moves first.
    PenteGame::Config config = PenteGame::Config::gomoku();
    config.boardSize = 3;
    PenteGame game(config);
    game.reset();

    PNS::Config cfg = smallConfig();
    cfg.timeBudgetSeconds = 5.0;
    PNS solver(cfg);
    PNS::Result result = solver.solve(game);

    CHECK(result.status == PNS::Status::DISPROVEN);
}
