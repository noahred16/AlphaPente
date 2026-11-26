#include "PenteGame.hpp"
#include "GameUtils.hpp"
#include "Profiler.hpp"
#include "RenjuForbiddenPointFinder.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>

PenteGame::PenteGame(const Config &config) : config_(config), rng_(config.seed ? config.seed : std::random_device{}()) {
    reset();
}

void PenteGame::reset() {
    blackStones.clear();
    whiteStones.clear();

    // promising starts with only the center (the only valid first move)
    promisingMovesVector.clear();
    promisingMovesVector.reserve(361);
    promisingMoveIndex.fill(INVALID_INDEX);
    int center = BOARD_SIZE / 2;
    promisingMovesVector.emplace_back(center, center);
    promisingMoveIndex[encodePos(center, center)] = 0;

    currentPlayer = BLACK;
    blackCaptures = 0;
    whiteCaptures = 0;
    moveCount = 0;
    lastMove = Move();
    hash_ = Zobrist::instance().computeFullHash(blackStones, whiteStones, blackCaptures, whiteCaptures);
}

bool PenteGame::makeMove(const char *move) {
    auto [x, y] = GameUtils::parseMove(move);
    if (blackStones.getBit(x, y) || whiteStones.getBit(x, y)) {
        return false;
    }

    // if move is not legal, setLegalMove first.
    // legal moves
    const auto &legalMoves = getLegalMoves();
    int mx = x, my = y;
    auto it =
        std::find_if(legalMoves.begin(), legalMoves.end(), [mx, my](const Move &m) { return m.x == mx && m.y == my; });
    bool isInLegalMoves = (it != legalMoves.end());
    if (!isInLegalMoves) {
        setLegalMove(x, y);
    }

    // setLegalMove(x, y);
    return makeMove(x, y);
}

bool PenteGame::makeMove(int x, int y, Undo *outUndo) {
    PROFILE_SCOPE("PenteGame::makeMove");

    const auto &zob = Zobrist::instance();
    int pIdx = Zobrist::playerIndex(currentPlayer);
    int cell = y * BOARD_SIZE + x;

    // Place stone
    if (currentPlayer == BLACK) {
        blackStones.setBit(x, y);
    } else {
        whiteStones.setBit(x, y);
    }
    hash_ ^= zob.stoneKeys[pIdx][cell];
    clearLegalMove(x, y, outUndo);

    // Check and perform captures
    if (config_.capturesEnabled) {
        if (currentPlayer == BLACK) {
            int oldCap = blackCaptures;
            blackCaptures += checkAndCapture(x, y, outUndo);
            hash_ ^= zob.captureKeys[0][oldCap];
            hash_ ^= zob.captureKeys[0][blackCaptures];
        } else {
            int oldCap = whiteCaptures;
            whiteCaptures += checkAndCapture(x, y, outUndo);
            hash_ ^= zob.captureKeys[1][oldCap];
            hash_ ^= zob.captureKeys[1][whiteCaptures];
        }
    }

    lastMove = Move(x, y);
    moveCount++;
    currentPlayer = (currentPlayer == BLACK) ? WHITE : BLACK;

    return true;
}

int PenteGame::checkAndCapture(int x, int y, Undo *outUndo) {
    int totalCapturedStones = 0;

    BitBoard &myStones = (currentPlayer == BLACK) ? blackStones : whiteStones;
    BitBoard &oppStones = (currentPlayer == BLACK) ? whiteStones : blackStones;

    const auto &zob = Zobrist::instance();
    int oppIdx = Zobrist::playerIndex((currentPlayer == BLACK) ? WHITE : BLACK);

    static const int dirs[8][2] = {{0, 1}, {1, 0}, {1, 1}, {-1, 1}, {0, -1}, {-1, 0}, {-1, -1}, {1, -1}};

    BitBoard capturedBits;

    // Hoist config check outside loop for better branch prediction
    if (config_.keryoRules) {
        // Keryo path: check 3-stone captures first, then fall back to 2-stone
        for (int i = 0; i < 8; i++) {
            int dx = dirs[i][0];
            int dy = dirs[i][1];

            // Pre-compute all offsets once per direction
            int x1 = x + dx, y1 = y + dy;
            int x2 = x + dx * 2, y2 = y + dy * 2;
            int x3 = x + dx * 3, y3 = y + dy * 3;
            int x4 = x + dx * 4, y4 = y + dy * 4;

            // 1. Try Keryo-style capture of 3 (X O O O X)
            if (x4 >= 0 && x4 < BOARD_SIZE && y4 >= 0 && y4 < BOARD_SIZE) {
                // Use unchecked access - bounds already validated for furthest point
                if (oppStones.getBitUnchecked(x1, y1) && oppStones.getBitUnchecked(x2, y2) &&
                    oppStones.getBitUnchecked(x3, y3) && myStones.getBitUnchecked(x4, y4)) {
                    oppStones.clearBitUnchecked(x1, y1);
                    oppStones.clearBitUnchecked(x2, y2);
                    oppStones.clearBitUnchecked(x3, y3);

                    hash_ ^= zob.stoneKeys[oppIdx][y1 * BOARD_SIZE + x1];
                    hash_ ^= zob.stoneKeys[oppIdx][y2 * BOARD_SIZE + x2];
                    hash_ ^= zob.stoneKeys[oppIdx][y3 * BOARD_SIZE + x3];

                    capturedBits.setBitUnchecked(x1, y1);
                    capturedBits.setBitUnchecked(x2, y2);
                    capturedBits.setBitUnchecked(x3, y3);

                    totalCapturedStones += 3;
                    continue;
                }
            }

            // 2. Fall back to standard capture of 2 (X O O X)
            if (x3 >= 0 && x3 < BOARD_SIZE && y3 >= 0 && y3 < BOARD_SIZE) {
                if (oppStones.getBitUnchecked(x1, y1) && oppStones.getBitUnchecked(x2, y2) &&
                    myStones.getBitUnchecked(x3, y3)) {
                    oppStones.clearBitUnchecked(x1, y1);
                    oppStones.clearBitUnchecked(x2, y2);

                    hash_ ^= zob.stoneKeys[oppIdx][y1 * BOARD_SIZE + x1];
                    hash_ ^= zob.stoneKeys[oppIdx][y2 * BOARD_SIZE + x2];

                    capturedBits.setBitUnchecked(x1, y1);
                    capturedBits.setBitUnchecked(x2, y2);

                    totalCapturedStones += 2;
                }
            }
        }
    } else {
        // Standard path: only 2-stone captures
        for (int i = 0; i < 8; i++) {
            int dx = dirs[i][0];
            int dy = dirs[i][1];

            // Pre-compute offsets
            int x1 = x + dx, y1 = y + dy;
            int x2 = x + dx * 2, y2 = y + dy * 2;
            int x3 = x + dx * 3, y3 = y + dy * 3;

            if (x3 >= 0 && x3 < BOARD_SIZE && y3 >= 0 && y3 < BOARD_SIZE) {
                if (oppStones.getBitUnchecked(x1, y1) && oppStones.getBitUnchecked(x2, y2) &&
                    myStones.getBitUnchecked(x3, y3)) {
                    oppStones.clearBitUnchecked(x1, y1);
                    oppStones.clearBitUnchecked(x2, y2);

                    hash_ ^= zob.stoneKeys[oppIdx][y1 * BOARD_SIZE + x1];
                    hash_ ^= zob.stoneKeys[oppIdx][y2 * BOARD_SIZE + x2];

                    capturedBits.setBitUnchecked(x1, y1);
                    capturedBits.setBitUnchecked(x2, y2);

                    totalCapturedStones += 2;
                }
            }
        }
    }

    if (totalCapturedStones > 0) {
        if (outUndo) {
            capturedBits.forEachSetBit([&](int cell) {
                outUndo->capturedCells.emplace_back(cell % BOARD_SIZE, cell / BOARD_SIZE);
            });
        }
        patchPromisingMovesAfterCaptures(capturedBits, outUndo);
    }

    return totalCapturedStones;
}

void PenteGame::patchPromisingMovesAfterCaptures(const BitBoard &capturedBits, Undo *outUndo) {
    PROFILE_SCOPE("PenteGame::patchPromisingMovesAfterCaptures");
    // Build the set of cells to re-evaluate: captured positions + their dilation neighborhoods
    BitBoard toCheck;
    capturedBits.forEachSetBit([&](int cell) {
        int cx = cell % BOARD_SIZE, cy = cell / BOARD_SIZE;
        toCheck.setBitUnchecked(cx, cy);
        for (int i = 0; i < config_.numOffsets; i++) {
            int nx = cx + dirs[i][0], ny = cy + dirs[i][1];
            if (nx >= minIdx() && nx < maxIdx() && ny >= minIdx() && ny < maxIdx())
                toCheck.setBitUnchecked(nx, ny);
        }
    });

    toCheck.forEachSetBit([&](int cell) {
        int x = cell % BOARD_SIZE, y = cell / BOARD_SIZE;

        // Occupied cells are never promising
        if (blackStones.getBitUnchecked(x, y) || whiteStones.getBitUnchecked(x, y)) return;

        // Check if this empty cell has at least one occupied neighbor within dilation distance
        bool hasNeighbor = false;
        for (int i = 0; i < config_.numOffsets; i++) {
            int nx = x + dirs[i][0], ny = y + dirs[i][1];
            if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                if (blackStones.getBitUnchecked(nx, ny) || whiteStones.getBitUnchecked(nx, ny)) {
                    hasNeighbor = true;
                    break;
                }
            }
        }

        size_t pos = encodePos(x, y);
        bool inPromising = promisingMoveIndex[pos] != INVALID_INDEX;

        if (hasNeighbor && !inPromising) {
            promisingMovesVector.emplace_back(x, y);
            promisingMoveIndex[pos] = promisingMovesVector.size() - 1;
            if (outUndo) outUndo->vectorOps.push_back({true, Move(x, y)});
        } else if (!hasNeighbor && inPromising) {
            size_t idx = promisingMoveIndex[pos];
            size_t lastIdx = promisingMovesVector.size() - 1;
            if (idx != lastIdx) {
                Move last = promisingMovesVector.back();
                if (outUndo) outUndo->vectorOps.push_back({false, Move(x, y), idx, true, last});
                promisingMovesVector[idx] = last;
                promisingMoveIndex[encodePos(last.x, last.y)] = idx;
            } else {
                if (outUndo) outUndo->vectorOps.push_back({false, Move(x, y), idx, false, Move()});
            }
            promisingMovesVector.pop_back();
            promisingMoveIndex[pos] = INVALID_INDEX;
        }
    });
}

bool PenteGame::isLegalMove(int x, int y) const {
    if (x < minIdx() || x >= maxIdx() || y < minIdx() || y >= maxIdx()) {
        return false;
    }

    // First move (black) must be in center
    if (moveCount == 0) {
        return x == BOARD_SIZE / 2 && y == BOARD_SIZE / 2;
    }

    if (isRenjuForbidden(x, y)) {
        return false;
    }

    return true;
    // TODO implement proper valid move check
    // return promisingMovesVector[encodePos(x, y)] != INVALID_INDEX;
}

// Builds a Renju forbidden-point finder from the current board. (x, y) must be empty in the
// physical board before calling isRenjuForbidden/isForbidden on it - the finder's checks assume so.
RenjuForbiddenPointFinder PenteGame::buildRenjuFinder() const {
    RenjuForbiddenPointFinder finder(config_.boardSize);
    int offset = minIdx();
    blackStones.forEachSetBit([&](int cell) {
        int x = cell % BOARD_SIZE, y = cell / BOARD_SIZE;
        finder.setStone(x - offset, y - offset, RenjuForbiddenPointFinder::BLACK);
    });
    whiteStones.forEachSetBit([&](int cell) {
        int x = cell % BOARD_SIZE, y = cell / BOARD_SIZE;
        finder.setStone(x - offset, y - offset, RenjuForbiddenPointFinder::WHITE);
    });
    return finder;
}

bool PenteGame::isRenjuForbidden(int x, int y) const {
    if (!config_.renjuForbiddenMoves || currentPlayer != BLACK) return false;
    if (blackStones.getBit(x, y) || whiteStones.getBit(x, y)) return false; // occupied cells aren't forbidden-move candidates
    int offset = minIdx();
    return buildRenjuFinder().isForbidden(x - offset, y - offset);
}

const std::vector<PenteGame::Move> &PenteGame::getRenjuLegalMoves() const {
    PROFILE_SCOPE("PenteGame::getRenjuLegalMoves");
    RenjuForbiddenPointFinder finder = buildRenjuFinder();
    int offset = minIdx();

    renjuLegalMovesBuffer.clear();
    renjuLegalMovesBuffer.reserve(promisingMovesVector.size());
    for (const Move &m : promisingMovesVector) {
        if (!finder.isForbidden(m.x - offset, m.y - offset)) {
            renjuLegalMovesBuffer.push_back(m);
        }
    }
    return renjuLegalMovesBuffer;
}

const std::vector<PenteGame::Move> &PenteGame::getLegalMoves() const {
    PROFILE_SCOPE("PenteGame::getLegalMoves");
    if (config_.tournamentRule && moveCount == 2 && blackStones.getBit(9, 9)) {
        return getTournamentRulePerimeter();
    }
    if (config_.renjuForbiddenMoves && currentPlayer == BLACK) {
        return getRenjuLegalMoves();
    }
    // assumption that we can treat promising moves as legal moves.
    // done to reduce search space.
    return promisingMovesVector;
}

PenteGame::Player PenteGame::getWinner() const {
    PROFILE_SCOPE("PenteGame::getWinner");

    // Check for capture wins
    if (blackCaptures >= config_.capturesToWin)
        return BLACK;
    if (whiteCaptures >= config_.capturesToWin)
        return WHITE;

    // Check for five in a row
    if (currentPlayer == WHITE && checkFiveInRow(lastMove.x, lastMove.y)) {
        return BLACK; // Black just moved and won
    } else if (currentPlayer == BLACK && checkFiveInRow(lastMove.x, lastMove.y)) {
        return WHITE; // White just moved and won
    }

    return NONE;
}

bool PenteGame::isGameOver() const {
    PROFILE_SCOPE("PenteGame::isGameOver");
    return getWinner() != NONE;
}

bool PenteGame::checkFiveInRow(int x, int y) const {
    // Get the stones of the player who just moved
    bool moverIsBlack = (currentPlayer == WHITE);
    const BitBoard &stones = moverIsBlack ? blackStones : whiteStones;

    // Check all 4 directions through the last move
    const int dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};

    for (auto [dx, dy] : dirs) {
        int count = 1; // Count the stone we just placed

        // Count in positive direction
        count += countConsecutive(stones, x, y, dx, dy);

        // Count in negative direction
        count += countConsecutive(stones, x, y, -dx, -dy);

        if (count >= 5) {
            // Renju: an overline (6+) does not win for Black, only an exact five does.
            if (config_.renjuForbiddenMoves && moverIsBlack && count != 5) continue;
            return true;
        }
    }

    return false;
}

int PenteGame::countConsecutive(const BitBoard &stones, int x, int y, int dx, int dy) const {
    int count = 0;
    int nx = x + dx;
    int ny = y + dy;

    while (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE && stones.getBitUnchecked(nx, ny)) {
        count++;
        nx += dx;
        ny += dy;
    }

    return count;
}

std::vector<PenteGame::Move> PenteGame::getPromisingMoves(int distance) const {
    PROFILE_SCOPE("PenteGame::getPromisingMoves");

    if (distance != 1 && distance != 2 && distance != 15) {
        throw std::invalid_argument("getPromisingMoves: distance must be 1, 2, or 15");
    }

    BitBoard occupied = blackStones | whiteStones;
    BitBoard nearby;
    if (distance == 1) {
        nearby = occupied.dilate();
    } else if (distance == 15) {
        nearby = occupied.dilate1_5();
    } else {
        nearby = occupied.dilate2();
    }

    // Remove occupied squares
    nearby = nearby & ~occupied;

    std::vector<Move> moves = nearby.getSetPositions<Move>();
    if (minIdx() > 0) {
        moves.erase(std::remove_if(moves.begin(), moves.end(),
                                    [this](const Move &m) {
                                        return m.x < minIdx() || m.x >= maxIdx() || m.y < minIdx() || m.y >= maxIdx();
                                    }),
                    moves.end());
    }
    return moves;
}

PenteGame::Move PenteGame::getRandomPromisingMove() const {
    // Deliberately NOT routed through getLegalMoves(): rollouts are a cheap heuristic fallback for
    // value estimation (not the actual search path, which already filters correctly via
    // evaluatePolicy -> getLegalMoves()), and getLegalMoves() is expensive for Renju (a full
    // forbidden-point scan). Called up to maxRolloutDepth_ times per rollout, so it must stay O(1).
    if (promisingMovesVector.empty())
        return Move();
    std::uniform_int_distribution<size_t> dis(0, promisingMovesVector.size() - 1);
    return promisingMovesVector[dis(rng_)];
}

PenteGame PenteGame::clone() const {
    return *this; // Default copy constructor handles everything
}

void PenteGame::syncFrom(const PenteGame &other) {
    config_ = other.config_;
    blackStones = other.blackStones;
    whiteStones = other.whiteStones;
    promisingMovesVector = other.promisingMovesVector;
    promisingMoveIndex = other.promisingMoveIndex;
    currentPlayer = other.currentPlayer;
    blackCaptures = other.blackCaptures;
    whiteCaptures = other.whiteCaptures;
    moveCount = other.moveCount;
    lastMove = other.lastMove;
    hash_ = other.hash_;
    // Note: rng_ intentionally NOT copied - each game instance advances its own rng
}

PenteGame::Undo PenteGame::makeMoveWithUndo(int x, int y) {
    Undo undo;
    undo.x = x;
    undo.y = y;
    undo.mover = currentPlayer;
    undo.oldHash = hash_;
    undo.oldBlackCaptures = blackCaptures;
    undo.oldWhiteCaptures = whiteCaptures;
    undo.oldMoveCount = moveCount;
    undo.oldLastMove = lastMove;

    makeMove(x, y, &undo);

    return undo;
}

void PenteGame::unmakeMove(const Undo &undo) {
    // Reverse the promising-move log in exact reverse order: an ADD is always
    // undone by popping the tail (guaranteed current, since nothing after it
    // touched the vector), and a REMOVE is undone by restoring the removed
    // move to its slot - and, if its removal swapped another move into that
    // slot, putting that move back at the tail position it came from.
    for (auto it = undo.vectorOps.rbegin(); it != undo.vectorOps.rend(); ++it) {
        const Undo::VectorOp &op = *it;
        if (op.isAdd) {
            promisingMovesVector.pop_back();
            promisingMoveIndex[encodePos(op.move.x, op.move.y)] = INVALID_INDEX;
        } else if (op.wasSwapped) {
            promisingMovesVector.push_back(op.swappedMove);
            size_t lastIdx = promisingMovesVector.size() - 1;
            promisingMoveIndex[encodePos(op.swappedMove.x, op.swappedMove.y)] = lastIdx;
            promisingMovesVector[op.idx] = op.move;
            promisingMoveIndex[encodePos(op.move.x, op.move.y)] = op.idx;
        } else {
            promisingMovesVector.push_back(op.move);
            promisingMoveIndex[encodePos(op.move.x, op.move.y)] = promisingMovesVector.size() - 1;
        }
    }

    // Restore captured stones to the opponent's board.
    Player opponent = (undo.mover == BLACK) ? WHITE : BLACK;
    BitBoard &oppStones = (opponent == BLACK) ? blackStones : whiteStones;
    for (const Move &m : undo.capturedCells) {
        oppStones.setBitUnchecked(m.x, m.y);
    }

    // Remove the placed stone.
    BitBoard &myStones = (undo.mover == BLACK) ? blackStones : whiteStones;
    myStones.clearBitUnchecked(undo.x, undo.y);

    currentPlayer = undo.mover;
    moveCount = undo.oldMoveCount;
    lastMove = undo.oldLastMove;
    hash_ = undo.oldHash;
    blackCaptures = undo.oldBlackCaptures;
    whiteCaptures = undo.oldWhiteCaptures;
}

uint64_t PenteGame::computeHash() const {
    const auto &zob = Zobrist::instance();
    return zob.computeFullHash(blackStones, whiteStones, blackCaptures, whiteCaptures);
}

uint64_t PenteGame::getHash() const {
    PROFILE_SCOPE("PenteGame::getHash");
    // if game is within first N moves, use canonical hash to increase transposition hits in opening book
    // int n = 10;
    // if (moveCount <= n) {
    //     return getCanonicalHash(); // has issue with the moves array not be canonical.
    // }
    return hash_;
}

uint64_t PenteGame::getCanonicalHash(int &outSym) const {
    PROFILE_SCOPE("PenteGame::getCanonicalHash");
    const auto &zob = Zobrist::instance();
    return zob.computeCanonicalHash(blackStones, whiteStones, blackCaptures, whiteCaptures, outSym);
}

PenteGame::Player PenteGame::getStoneAt(int x, int y) const {
    if (blackStones.getBit(x, y))
        return BLACK;
    if (whiteStones.getBit(x, y))
        return WHITE;
    return NONE;
}

float PenteGame::evaluateMove(Move move) const {
    // Scoring weights
    constexpr float DEFAULT_SCORE = 1.0f;
    constexpr float CAPTURE_SCORE = 6.0f;
    constexpr float CREATE_OPEN_THREE_SCORE = 15.0f;
    constexpr float CREATE_FIVE_THREAT_SCORE = 20.0f;
    // Blocking a threat is worth more than making the equivalent threat yourself -
    // one consistent multiplier instead of independently-tuned block/create pairs
    // (the old BLOCK_CAPTURE_SCORE=4 < CAPTURE_SCORE=6 was backwards).
    constexpr float DEFENSE_WEIGHT = 1.33f;
    constexpr float BLOCK_CAPTURE_SCORE = CAPTURE_SCORE * DEFENSE_WEIGHT;
    constexpr float BLOCK_OPEN_THREE_SCORE = CREATE_OPEN_THREE_SCORE * DEFENSE_WEIGHT;
    constexpr float BLOCK_FIVE_THREAT_SCORE = CREATE_FIVE_THREAT_SCORE * DEFENSE_WEIGHT;
    constexpr float VULNERABLE_MOVE_PENALTY = -20.0f;
    // Two or more forcing threats from one stone are usually unstoppable (the
    // opponent can only answer one), so reward that above the plain linear sum.
    constexpr float FORK_BONUS = 30.0f;
    // Matches the immediate-win sentinel used below for five-in-a-row.
    constexpr float CAPTURE_WIN_SCORE = 200.0f;
    constexpr float CAPTURE_URGENT_BONUS = 40.0f; // one capture away from winning/losing by captures

    int x = move.x;
    int y = move.y;
    if (promisingMoveIndex[encodePos(x, y)] == INVALID_INDEX)
        return 0.0f;
    int captureCount = 0;
    int blockCaptureCount = 0;
    int createOpenThreeCount = 0;
    int blockOpenThreeCount = 0;
    int createFiveThreatCount = 0;
    int blockFiveThreatCount = 0;
    bool isVulnerableMove = false;

    const BitBoard &myStones = (currentPlayer == BLACK) ? blackStones : whiteStones;
    const BitBoard &oppStones = (currentPlayer == BLACK) ? whiteStones : blackStones;

    // Helper lambdas
    auto inBounds = [](int px, int py) { return px >= 0 && px < BOARD_SIZE && py >= 0 && py < BOARD_SIZE; };
    auto isEmpty = [&](int px, int py) {
        return inBounds(px, py) && !myStones.getBitUnchecked(px, py) && !oppStones.getBitUnchecked(px, py);
    };
    auto hasMy = [&](int px, int py) { return inBounds(px, py) && myStones.getBitUnchecked(px, py); };
    auto hasOpp = [&](int px, int py) { return inBounds(px, py) && oppStones.getBitUnchecked(px, py); };

    // 8 directions for capture checks
    static const int dirs[8][2] = {{0, 1}, {1, 0}, {1, 1}, {-1, 1}, {0, -1}, {-1, 0}, {-1, -1}, {1, -1}};

    for (int i = 0; i < 8; i++) {
        int dx = dirs[i][0];
        int dy = dirs[i][1];

        int x1 = x + dx, y1 = y + dy;
        int x2 = x + dx * 2, y2 = y + dy * 2;
        int x3 = x + dx * 3, y3 = y + dy * 3;

        if (x3 >= 0 && x3 < BOARD_SIZE && y3 >= 0 && y3 < BOARD_SIZE) {
            // Capture: myStone - oppStone - oppStone - _ (we complete capture)
            if (oppStones.getBitUnchecked(x1, y1) && oppStones.getBitUnchecked(x2, y2) &&
                myStones.getBitUnchecked(x3, y3)) {
                captureCount++;
            }
            // Block capture: oppStone - myStone - myStone - _ (we prevent their capture)
            else if (myStones.getBitUnchecked(x1, y1) && myStones.getBitUnchecked(x2, y2) &&
                     oppStones.getBitUnchecked(x3, y3)) {
                blockCaptureCount++;
            }
        }

        // NEW: Check if this move creates a capturable position
        // Pattern: opponent can capture if: O [P] M _
        // where [P] is our proposed move, M is our existing stone
        // After we place at x,y, opponent could capture us

        // Check if placing here creates: O P M _ (opponent - us - myStone - empty)
        int xBack = x - dx, yBack = y - dy;
        if (inBounds(xBack, yBack) && hasOpp(xBack, yBack) && hasMy(x1, y1) && isEmpty(x2, y2)) {
            isVulnerableMove = true;
        }

        // Also check reverse: _ M P O (empty - myStone - us - opponent)
        if (hasMy(xBack, yBack) && isEmpty(x - dx * 2, y - dy * 2) && hasOpp(x1, y1)) {
            isVulnerableMove = true;
        }

        // For Keryo rules, also check 3-stone captures
        if (config_.keryoRules) {
            int x4 = x + dx * 4;
            int y4 = y + dy * 4;

            // O P M M _ (opponent could capture 3)
            if (inBounds(x4, y4) && hasOpp(xBack, yBack) && hasMy(x1, y1) && hasMy(x2, y2) && isEmpty(x3, y3)) {
                isVulnerableMove = true;
            }

            // _ M M P O (reverse 3-stone capture)
            if (hasMy(xBack, yBack) && hasMy(x - dx * 2, y - dy * 2) && isEmpty(x - dx * 3, y - dy * 3) &&
                hasOpp(x1, y1)) {
                isVulnerableMove = true;
            }
        }
    }

    // 4 line directions for open three and five threat checks
    static const int lineDirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};

    for (int i = 0; i < 4; i++) {
        int dx = lineDirs[i][0];
        int dy = lineDirs[i][1];

        // Count consecutive stones from position (not including position itself)
        int posCount = countConsecutive(myStones, x, y, dx, dy);
        int negCount = countConsecutive(myStones, x, y, -dx, -dy);
        int total = 1 + posCount + negCount;

        // === CREATE FIVE THREAT (OPEN FOUR) DETECTION ===
        // An open four means the opponent must block or we win next turn

        // Immediate win: placing here completes 5+ in a row
        if (total >= 5) {
            return 200.0f;
        }

        // Pattern 1: Solid four with one open end: X X X X _ or _ X X X X
        if (total == 4) {
            int posEndX = x + dx * (posCount + 1);
            int posEndY = y + dy * (posCount + 1);
            int negEndX = x - dx * (negCount + 1);
            int negEndY = y - dy * (negCount + 1);

            // At least one end must be open
            if (isEmpty(posEndX, posEndY) || isEmpty(negEndX, negEndY)) {
                createFiveThreatCount++;
            }
        }

        // Pattern 2: X X X _ X (gap in position 4)
        if (posCount == 3 && isEmpty(x + dx * 4, y + dy * 4) && hasMy(x + dx * 5, y + dy * 5)) {
            createFiveThreatCount++;
        }
        if (negCount == 3 && isEmpty(x - dx * 4, y - dy * 4) && hasMy(x - dx * 5, y - dy * 5)) {
            createFiveThreatCount++;
        }

        // Pattern 3: X X _ X X (gap in position 3)
        if (posCount == 2 && isEmpty(x + dx * 3, y + dy * 3) && hasMy(x + dx * 4, y + dy * 4) &&
            hasMy(x + dx * 5, y + dy * 5)) {
            createFiveThreatCount++;
        }
        if (negCount == 2 && isEmpty(x - dx * 3, y - dy * 3) && hasMy(x - dx * 4, y - dy * 4) &&
            hasMy(x - dx * 5, y - dy * 5)) {
            createFiveThreatCount++;
        }

        // Pattern 4: X _ X X X (gap in position 2)
        if (posCount == 1 && isEmpty(x + dx * 2, y + dy * 2) && hasMy(x + dx * 3, y + dy * 3) &&
            hasMy(x + dx * 4, y + dy * 4) && hasMy(x + dx * 5, y + dy * 5)) {
            createFiveThreatCount++;
        }
        if (negCount == 1 && isEmpty(x - dx * 2, y - dy * 2) && hasMy(x - dx * 3, y - dy * 3) &&
            hasMy(x - dx * 4, y - dy * 4) && hasMy(x - dx * 5, y - dy * 5)) {
            createFiveThreatCount++;
        }

        // Pattern 5: _ X X X X (gap at position 1, looking backward)
        if (negCount == 4 && isEmpty(x - dx * 5, y - dy * 5)) {
            createFiveThreatCount++;
        }
        if (posCount == 4 && isEmpty(x + dx * 5, y + dy * 5)) {
            createFiveThreatCount++;
        }

        // === BLOCK OPPONENT'S FIVE THREAT ===
        int oppPosCount = countConsecutive(oppStones, x, y, dx, dy);
        int oppNegCount = countConsecutive(oppStones, x, y, -dx, -dy);
        int oppTotal = 1 + oppPosCount + oppNegCount;

        // Blocking an immediate opponent win (they have 4 in a row adjacent to this square)
        if (oppTotal >= 5) {
            return 200.0f;
        }

        // Blocking solid four: O O O O P or P O O O O
        if (oppPosCount == 4) {
            blockFiveThreatCount++;
        }
        if (oppNegCount == 4) {
            blockFiveThreatCount++;
        }

        // Block O O O _ O patterns (filling the gap blocks the threat)
        // Pattern: P is placed in the gap of O O O _ O
        if (oppPosCount == 0 && oppNegCount == 3 && hasOpp(x + dx, y + dy)) {
            // Check pattern: O O O P O (we're filling gap)
            if (inBounds(x + dx * 2, y + dy * 2) && hasOpp(x + dx * 2, y + dy * 2)) {
                blockFiveThreatCount++;
            }
        }
        if (oppNegCount == 0 && oppPosCount == 3 && hasOpp(x - dx, y - dy)) {
            // Check pattern: O P O O O (we're filling gap)
            if (inBounds(x - dx * 2, y - dy * 2) && hasOpp(x - dx * 2, y - dy * 2)) {
                blockFiveThreatCount++;
            }
        }

        // Block O O _ O O (P fills the middle gap)
        if (oppPosCount == 2 && oppNegCount == 2) {
            blockFiveThreatCount++;
        }

        // Block O _ O O O (P fills gap at position 2)
        if (oppPosCount == 3 && oppNegCount == 0 && hasOpp(x - dx, y - dy)) {
            blockFiveThreatCount++;
        }
        if (oppNegCount == 3 && oppPosCount == 0 && hasOpp(x + dx, y + dy)) {
            blockFiveThreatCount++;
        }

        // Block O O O _ O (P fills gap at position 4)
        if (oppNegCount == 3 && isEmpty(x + dx, y + dy) && hasOpp(x + dx * 2, y + dy * 2)) {
            blockFiveThreatCount++;
        }
        if (oppPosCount == 3 && isEmpty(x - dx, y - dy) && hasOpp(x - dx * 2, y - dy * 2)) {
            blockFiveThreatCount++;
        }

        // === OPEN THREE DETECTION (existing code) ===
        // Solid open three: _ X X X _ (total == 3 with both ends open)
        if (total == 3) {
            int posEndX = x + dx * (posCount + 1);
            int posEndY = y + dy * (posCount + 1);
            int negEndX = x - dx * (negCount + 1);
            int negEndY = y - dy * (negCount + 1);

            if (isEmpty(posEndX, posEndY) && isEmpty(negEndX, negEndY)) {
                createOpenThreeCount++;
            }
        }

        // Gap open three patterns (X_XX and XX_X with open ends)
        // Pattern 1: P _ X X (place, gap, two stones)
        if (isEmpty(x + dx, y + dy) && hasMy(x + dx * 2, y + dy * 2) && hasMy(x + dx * 3, y + dy * 3)) {
            if (isEmpty(x - dx, y - dy) && isEmpty(x + dx * 4, y + dy * 4)) {
                createOpenThreeCount++;
            }
        }
        // Pattern 2: X _ P X (stone, gap, place, stone)
        if (hasMy(x - dx * 2, y - dy * 2) && isEmpty(x - dx, y - dy) && hasMy(x + dx, y + dy)) {
            if (isEmpty(x - dx * 3, y - dy * 3) && isEmpty(x + dx * 2, y + dy * 2)) {
                createOpenThreeCount++;
            }
        }
        // Pattern 3: X _ X P (stone, gap, stone, place)
        if (hasMy(x - dx * 3, y - dy * 3) && isEmpty(x - dx * 2, y - dy * 2) && hasMy(x - dx, y - dy)) {
            if (isEmpty(x - dx * 4, y - dy * 4) && isEmpty(x + dx, y + dy)) {
                createOpenThreeCount++;
            }
        }
        // Pattern 4: P X _ X (place, stone, gap, stone)
        if (hasMy(x + dx, y + dy) && isEmpty(x + dx * 2, y + dy * 2) && hasMy(x + dx * 3, y + dy * 3)) {
            if (isEmpty(x - dx, y - dy) && isEmpty(x + dx * 4, y + dy * 4)) {
                createOpenThreeCount++;
            }
        }
        // Pattern 5: X P _ X (stone, place, gap, stone)
        if (hasMy(x - dx, y - dy) && isEmpty(x + dx, y + dy) && hasMy(x + dx * 2, y + dy * 2)) {
            if (isEmpty(x - dx * 2, y - dy * 2) && isEmpty(x + dx * 3, y + dy * 3)) {
                createOpenThreeCount++;
            }
        }
        // Pattern 6: X X _ P (stone, stone, gap, place)
        if (hasMy(x - dx * 3, y - dy * 3) && hasMy(x - dx * 2, y - dy * 2) && isEmpty(x - dx, y - dy)) {
            if (isEmpty(x - dx * 4, y - dy * 4) && isEmpty(x + dx, y + dy)) {
                createOpenThreeCount++;
            }
        }

        // Block opponent's solid open three: P O O O _ or _ O O O P
        if (oppPosCount == 3 && isEmpty(x + dx * 4, y + dy * 4)) {
            blockOpenThreeCount++;
        }
        if (oppNegCount == 3 && isEmpty(x - dx * 4, y - dy * 4)) {
            blockOpenThreeCount++;
        }

        // Block opponent's gap open three
        // P O _ O O (blocking O_OO at far left)
        if (hasOpp(x + dx, y + dy) && isEmpty(x + dx * 2, y + dy * 2) && hasOpp(x + dx * 3, y + dy * 3) &&
            hasOpp(x + dx * 4, y + dy * 4)) {
            if (isEmpty(x + dx * 5, y + dy * 5)) {
                blockOpenThreeCount++;
            }
        }
        // O O _ O P (blocking OO_O at far right)
        if (hasOpp(x - dx, y - dy) && isEmpty(x - dx * 2, y - dy * 2) && hasOpp(x - dx * 3, y - dy * 3) &&
            hasOpp(x - dx * 4, y - dy * 4)) {
            if (isEmpty(x - dx * 5, y - dy * 5)) {
                blockOpenThreeCount++;
            }
        }
        // P O O _ O (blocking OO_O at left)
        if (hasOpp(x + dx, y + dy) && hasOpp(x + dx * 2, y + dy * 2) && isEmpty(x + dx * 3, y + dy * 3) &&
            hasOpp(x + dx * 4, y + dy * 4)) {
            if (isEmpty(x + dx * 5, y + dy * 5)) {
                blockOpenThreeCount++;
            }
        }
        // O _ O O P (blocking O_OO at right)
        if (hasOpp(x - dx, y - dy) && hasOpp(x - dx * 2, y - dy * 2) && isEmpty(x - dx * 3, y - dy * 3) &&
            hasOpp(x - dx * 4, y - dy * 4)) {
            if (isEmpty(x - dx * 5, y - dy * 5)) {
                blockOpenThreeCount++;
            }
        }
    }

    float score = DEFAULT_SCORE;
    score += captureCount * CAPTURE_SCORE;
    score += blockCaptureCount * BLOCK_CAPTURE_SCORE;
    score += createOpenThreeCount * CREATE_OPEN_THREE_SCORE;
    score += blockOpenThreeCount * BLOCK_OPEN_THREE_SCORE;
    score += createFiveThreatCount * CREATE_FIVE_THREAT_SCORE;
    score += blockFiveThreatCount * BLOCK_FIVE_THREAT_SCORE;

    // Fork bonus: two-plus forcing threats created by one stone (e.g. a double
    // open three) can't both be answered by the opponent's next move.
    if (createOpenThreeCount + createFiveThreatCount >= 2) {
        score += FORK_BONUS;
    }

    // Scale capture scoring by proximity to the actual capture-win threshold
    // instead of a flat per-capture bonus.
    int myCaptures = (currentPlayer == BLACK) ? blackCaptures : whiteCaptures;
    int oppCaptures = (currentPlayer == BLACK) ? whiteCaptures : blackCaptures;

    if (captureCount > 0) {
        int stonesAfter = myCaptures + captureCount * 2;
        if (stonesAfter >= config_.capturesToWin) {
            return CAPTURE_WIN_SCORE; // this capture wins the game outright
        }
        if (stonesAfter >= config_.capturesToWin - 2) {
            score += CAPTURE_URGENT_BONUS;
        }
    }
    if (blockCaptureCount > 0) {
        int oppStonesIfUnblocked = oppCaptures + 2;
        if (oppStonesIfUnblocked >= config_.capturesToWin) {
            return CAPTURE_WIN_SCORE; // must block or the opponent wins by capture next
        }
        if (oppStonesIfUnblocked >= config_.capturesToWin - 2) {
            score += CAPTURE_URGENT_BONUS;
        }
    }

    // Apply penalty if this move is vulnerable to capture; scale it up sharply
    // if letting the opponent take it would hand them the capture win.
    if (isVulnerableMove) {
        int oppStonesIfCaptured = oppCaptures + 2;
        score += (oppStonesIfCaptured >= config_.capturesToWin) ? VULNERABLE_MOVE_PENALTY * 10.0f
                                                                 : VULNERABLE_MOVE_PENALTY;
    }

    // return max of 1 and score;
    return std::max(0.5f, score);
}

int PenteGame::countOpenFours(Player player) const {
    const BitBoard &stones = (player == BLACK) ? blackStones : whiteStones;
    const BitBoard &oppStones = (player == BLACK) ? whiteStones : blackStones;

    int openFourCount = 0;

    // 4 line directions
    static const int lineDirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};

    // Scan the board for open four patterns: _XXXX_
    for (int y = 0; y < BOARD_SIZE; y++) {
        for (int x = 0; x < BOARD_SIZE; x++) {
            // Only check from stones of the player
            if (!stones.getBit(x, y))
                continue;

            for (int d = 0; d < 4; d++) {
                int dx = lineDirs[d][0];
                int dy = lineDirs[d][1];

                // Check for 4 consecutive stones starting at (x,y)
                // Pattern: _XXXX_ where first X is at (x,y)
                int x1 = x + dx, y1 = y + dy;
                int x2 = x + dx * 2, y2 = y + dy * 2;
                int x3 = x + dx * 3, y3 = y + dy * 3;

                // Check all 4 stones exist
                if (x3 < 0 || x3 >= BOARD_SIZE || y3 < 0 || y3 >= BOARD_SIZE)
                    continue;
                if (!stones.getBit(x1, y1) || !stones.getBit(x2, y2) || !stones.getBit(x3, y3))
                    continue;

                // Check both ends are empty (open)
                int beforeX = x - dx, beforeY = y - dy;
                int afterX = x + dx * 4, afterY = y + dy * 4;

                bool beforeOpen = (beforeX >= 0 && beforeX < BOARD_SIZE && beforeY >= 0 && beforeY < BOARD_SIZE &&
                                   !stones.getBit(beforeX, beforeY) && !oppStones.getBit(beforeX, beforeY));

                bool afterOpen = (afterX >= 0 && afterX < BOARD_SIZE && afterY >= 0 && afterY < BOARD_SIZE &&
                                  !stones.getBit(afterX, afterY) && !oppStones.getBit(afterX, afterY));

                if (beforeOpen || afterOpen) {
                    openFourCount++;
                }
            }
        }
    }

    // Each open four is counted once (from the first stone in the direction)
    return openFourCount;
}

float PenteGame::evaluatePosition() const {
    PROFILE_SCOPE("PenteGame::evaluatePosition");
    // return 0.0f;
    // Scoring weights
    // constexpr float CAPTURE_WEIGHT = 0.08f;
    // constexpr float OPEN_FOUR_WEIGHT = 0.45f;

    // // Count open fours for each side
    int myOpenFours = countOpenFours(currentPlayer);
    if (myOpenFours >= 1) {
        // DEBUG game utils print state and exit
        // GameUtils::printGameState(*this);
        // // print current player
        // std::cout << "Immediate win detected in evaluatePosition!" << std::endl;
        // exit(1);
        return 1.0f; // immediate win
    }
    int oppOpenFours = countOpenFours((currentPlayer == BLACK) ? WHITE : BLACK);
    if (oppOpenFours >= 1) {
        // GameUtils::printGameState(*this);
        // std::cout << "Immediate loss detected in evaluatePosition!" << std::endl;
        // exit(1);
        return -1.0f; // immediate loss
    }

    // // Get captures for current player and opponent
    int myCaptures, oppCaptures;
    if (currentPlayer == BLACK) {
        myCaptures = blackCaptures;
        oppCaptures = whiteCaptures;
    } else {
        myCaptures = whiteCaptures;
        oppCaptures = blackCaptures;
    }

    // if opp one person is leading by more than 2, consider it a win.
    if (myCaptures - oppCaptures > 5) {
        // DEBUG game utils print state and exit
        // GameUtils::printGameState(*this);
        // std::cout << "Strong advantage detected in evaluatePosition!" << std::endl;
        // exit(1);
        return 0.7f;
    }
    if (oppCaptures - myCaptures > 5) {
        // DEBUG game utils print state and exit
        // GameUtils::printGameState(*this);
        // std::cout << "Strong disadvantage detected in evaluatePosition!" << std::endl;
        // exit(1);
        return -0.7f;
    }

    // TODO check if opp has two open 3s
    // TODO, do we ever find positives?

    return 0.0f; // neutral position

    // // Calculate score
    // float score = 0.0f;
    // score += (myCaptures - oppCaptures) * CAPTURE_WEIGHT;
    // score += (myOpenFours - oppOpenFours) * OPEN_FOUR_WEIGHT;

    // // Clamp to [-1, 1]
    // if (score > 1.0f) score = 1.0f;
    // if (score < -1.0f) score = -1.0f;

    // return score;
}
