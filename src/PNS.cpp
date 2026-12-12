#include "PNS.hpp"
#include "Zobrist.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

PNS::PNS() : PNS(Config()) {}

PNS::PNS(const Config &config) : config_(config) {
    size_t n = 1;
    while (n < config_.numBuckets) n <<= 1;
    bucketMask_ = n - 1;
    store_.assign(n * 4, Node{});
}

const PNS::Node *PNS::lookup(uint64_t key) const {
    size_t bucket = (key & bucketMask_) * 4;
    for (size_t i = 0; i < 4; ++i) {
        const Node &node = store_[bucket + i];
        if (node.work != 0 && node.key == key) return &node;
    }
    return nullptr;
}

uint32_t PNS::storedWork(uint64_t key) const {
    const Node *node = lookup(key);
    return node ? node->work : 0;
}

void PNS::save(uint64_t key, uint32_t phi, uint32_t delta, uint64_t start) {
    uint64_t prevWork = storedWork(key);
    uint64_t thisWork = nodesVisited_ - start;
    uint32_t work = static_cast<uint32_t>(std::min<uint64_t>(prevWork + thisWork, 0xFFFFFFFFull));
    if (work == 0) work = 1; // "always at least 1"

    size_t bucket = (key & bucketMask_) * 4;
    Node *slots = &store_[bucket];

    auto write = [&](Node &slot) {
        slot.key = key;
        slot.phi = phi;
        slot.delta = delta;
        slot.work = work;
        slot.reserved = 0;
    };

    // 1. the slot with the same key
    for (int i = 0; i < 4; ++i) {
        if (slots[i].work != 0 && slots[i].key == key) {
            write(slots[i]);
            return;
        }
    }
    // 2. an empty slot
    for (int i = 0; i < 4; ++i) {
        if (slots[i].work == 0) {
            write(slots[i]);
            return;
        }
    }
    // 3. the unsolved slot with the least work
    int choice = -1;
    uint32_t leastWork = 0;
    for (int i = 0; i < 4; ++i) {
        bool solved = slots[i].phi == 0 || slots[i].delta == 0;
        if (!solved && (choice < 0 || slots[i].work < leastWork)) {
            choice = i;
            leastWork = slots[i].work;
        }
    }
    // 4. if all are solved, the slot with the least work
    if (choice < 0) {
        for (int i = 0; i < 4; ++i) {
            if (choice < 0 || slots[i].work < leastWork) {
                choice = i;
                leastWork = slots[i].work;
            }
        }
    }
    write(slots[choice]);
}

bool PNS::budgetExceeded() const {
    if (config_.maxNodes != 0 && nodesVisited_ >= config_.maxNodes) return true;
    if (hasDeadline_ && std::chrono::steady_clock::now() >= deadline_) return true;
    return false;
}

uint32_t PNS::sumPhi(const ChildVal *child, size_t count) {
    uint64_t sum = 0;
    for (size_t i = 0; i < count; ++i) {
        if (child[i].phi == INF) return INF;
        sum += child[i].phi;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(sum, static_cast<uint64_t>(INF - 1)));
}

uint32_t PNS::grow(uint32_t delta2, double epsilon) {
    if (delta2 == INF) return INF;
    double grown = std::max(static_cast<double>(delta2) + 1.0, std::ceil(delta2 * (1.0 + epsilon)));
    if (grown >= static_cast<double>(INF)) return INF;
    return static_cast<uint32_t>(grown);
}

uint64_t PNS::peekChildKey(const PenteGame &n, PenteGame::Move mv) const {
    const auto &zob = Zobrist::instance();
    const PenteGame::Config &cfg = n.getConfig();
    PenteGame::Player mover = n.getCurrentPlayer();
    PenteGame::Player opponent = (mover == PenteGame::BLACK) ? PenteGame::WHITE : PenteGame::BLACK;
    int myIdx = Zobrist::playerIndex(mover);
    int oppIdx = Zobrist::playerIndex(opponent);

    int x = mv.x, y = mv.y;
    uint64_t key = n.getHash() ^ zob.stoneKeys[myIdx][y * PenteGame::BOARD_SIZE + x];

    if (!cfg.capturesEnabled) return key;

    const BitBoard &myStones = (mover == PenteGame::BLACK) ? n.getBlackBitBoard() : n.getWhiteBitBoard();
    const BitBoard &oppStones = (mover == PenteGame::BLACK) ? n.getWhiteBitBoard() : n.getBlackBitBoard();
    static const int dirs[8][2] = {{0, 1}, {1, 0}, {1, 1}, {-1, 1}, {0, -1}, {-1, 0}, {-1, -1}, {1, -1}};
    constexpr int BOARD_SIZE = PenteGame::BOARD_SIZE;

    int totalCaptured = 0;
    for (int i = 0; i < 8; ++i) {
        int dx = dirs[i][0], dy = dirs[i][1];
        int x1 = x + dx, y1 = y + dy;
        int x2 = x + 2 * dx, y2 = y + 2 * dy;
        int x3 = x + 3 * dx, y3 = y + 3 * dy;

        if (cfg.keryoRules) {
            int x4 = x + 4 * dx, y4 = y + 4 * dy;
            if (x4 >= 0 && x4 < BOARD_SIZE && y4 >= 0 && y4 < BOARD_SIZE) {
                if (oppStones.getBitUnchecked(x1, y1) && oppStones.getBitUnchecked(x2, y2) &&
                    oppStones.getBitUnchecked(x3, y3) && myStones.getBitUnchecked(x4, y4)) {
                    key ^= zob.stoneKeys[oppIdx][y1 * BOARD_SIZE + x1];
                    key ^= zob.stoneKeys[oppIdx][y2 * BOARD_SIZE + x2];
                    key ^= zob.stoneKeys[oppIdx][y3 * BOARD_SIZE + x3];
                    totalCaptured += 3;
                    continue;
                }
            }
        }

        if (x3 >= 0 && x3 < BOARD_SIZE && y3 >= 0 && y3 < BOARD_SIZE) {
            if (oppStones.getBitUnchecked(x1, y1) && oppStones.getBitUnchecked(x2, y2) &&
                myStones.getBitUnchecked(x3, y3)) {
                key ^= zob.stoneKeys[oppIdx][y1 * BOARD_SIZE + x1];
                key ^= zob.stoneKeys[oppIdx][y2 * BOARD_SIZE + x2];
                totalCaptured += 2;
            }
        }
    }

    if (totalCaptured > 0) {
        int oldCap = (mover == PenteGame::BLACK) ? n.getBlackCaptures() : n.getWhiteCaptures();
        int newCap = oldCap + totalCaptured;
        key ^= zob.captureKeys[myIdx][oldCap];
        key ^= zob.captureKeys[myIdx][newCap];
    }

    return key;
}

std::pair<uint32_t, uint32_t> PNS::mid(PenteGame &n, uint32_t thPhi, uint32_t thDelta) {
    uint64_t start = nodesVisited_;
    ++nodesVisited_;

    uint64_t key = n.getHash();

    // "Previous move won the game" collapses to the same local (phi, delta) at
    // both OR and AND nodes - see df-pns.md section 3.
    if (n.isGameOver()) {
        save(key, INF, 0, start);
        return {INF, 0};
    }

    const std::vector<PenteGame::Move> &moves = n.getLegalMoves();
    bool isOrNode = (n.getCurrentPlayer() == attacker_);

    if (moves.empty()) {
        uint32_t phi = isOrNode ? INF : 0;
        uint32_t delta = isOrNode ? 0 : INF;
        save(key, phi, delta, start);
        return {phi, delta};
    }

    size_t numMoves = moves.size();
    assert(numMoves <= kMaxMoves);

    // Child keys are loop-invariant for this call (n doesn't change), so compute
    // them once up front rather than on every pass of the loop below. Computed
    // via peekChildKey (no clone) - only the move actually recursed into below
    // needs a real PenteGame clone.
    std::array<uint64_t, kMaxMoves> childKeys;
    for (size_t i = 0; i < numMoves; ++i) {
        childKeys[i] = peekChildKey(n, moves[i]);
    }

    // Move-ordering hint for the tie-break in the "best" selection below - see
    // Config::evaluator's own comment. Indexed the same as moves/childKeys,
    // not evaluatePolicy's own (sorted, so differently-indexed) return order;
    // scoreByPos re-aligns it by board position since Move has no ordering
    // of its own to sort/map by directly.
    //
    // Tried caching this per-key (df-pn revisits nodes by design, and this
    // isn't free) in Node's own spare field, keyed off the same lookup(key)
    // this function already does for its children. Measured hit rate across
    // several real positions at 2/10/30s budgets: ~1-2%, not worth the extra
    // Node field/save() parameter it needed - the overwhelming majority of
    // mid() calls here are first-ever visits to a brand-new position, not
    // repeat visits to one already scored, so there's little redundant work
    // to actually eliminate. Recomputing every call, same as peekChildKey
    // above it.
    std::array<float, kMaxMoves> childScore{};
    if (config_.evaluator) {
        std::array<float, kMaxMoves> scoreByPos{};
        for (const auto &[mv, score] : config_.evaluator->evaluatePolicy(n)) {
            scoreByPos[mv.y * PenteGame::BOARD_SIZE + mv.x] = score;
        }
        for (size_t i = 0; i < numMoves; ++i) {
            childScore[i] = scoreByPos[moves[i].y * PenteGame::BOARD_SIZE + moves[i].x];
        }
    }

    std::array<ChildVal, kMaxMoves> child{}; // unknown children start at (1, 1)

    while (true) {
        for (size_t i = 0; i < numMoves; ++i) {
            if (const Node *stored = lookup(childKeys[i])) {
                child[i].phi = stored->phi;
                child[i].delta = stored->delta;
            }
            // else: keep whatever child[i] already holds - a store miss doesn't
            // mean the child was never resolved, just that it isn't cached now.
        }

        uint32_t phi = INF;
        for (size_t i = 0; i < numMoves; ++i) phi = std::min(phi, child[i].delta);
        uint32_t delta = sumPhi(child.data(), numMoves);

        if (phi >= thPhi || delta >= thDelta || budgetExceeded()) {
            save(key, phi, delta, start);
            return {phi, delta};
        }

        size_t best = 0;
        for (size_t i = 1; i < numMoves; ++i) {
            // Equal-delta tie broken by the move-ordering hint (childScore,
            // all 0 and so a no-op when Config::evaluator is unset) rather
            // than by whichever one happens to come first in moves/childKeys.
            if (child[i].delta < child[best].delta ||
                (child[i].delta == child[best].delta && childScore[i] > childScore[best])) {
                best = i;
            }
        }
        uint32_t delta2 = INF;
        for (size_t i = 0; i < numMoves; ++i) {
            if (i != best && child[i].delta < delta2) delta2 = child[i].delta;
        }

        uint32_t cThPhi;
        if (thDelta == INF) {
            cThPhi = INF;
        } else {
            int64_t diff = static_cast<int64_t>(delta) - static_cast<int64_t>(child[best].phi);
            int64_t val = static_cast<int64_t>(thDelta) - diff;
            val = std::clamp<int64_t>(val, 0, INF);
            cThPhi = static_cast<uint32_t>(val);
        }
        uint32_t cThDelta = std::min(thPhi, grow(delta2, config_.epsilon));

        assert(child[best].phi < cThPhi && child[best].delta < cThDelta);

        PenteGame::Undo undo = n.makeMoveWithUndo(moves[best].x, moves[best].y);
        auto [cPhi, cDelta] = mid(n, cThPhi, cThDelta);
        n.unmakeMove(undo);
        child[best].phi = cPhi;
        child[best].delta = cDelta;
    }
}

PNS::Result PNS::solve(const PenteGame &root) {
    std::fill(store_.begin(), store_.end(), Node{});
    nodesVisited_ = 0;
    attacker_ = root.getCurrentPlayer();
    hasDeadline_ = config_.timeBudgetSeconds > 0.0;
    if (hasDeadline_) {
        deadline_ = std::chrono::steady_clock::now() +
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(config_.timeBudgetSeconds));
    }

    // One clone for the whole search - mid() mutates this in place via
    // makeMoveWithUndo()/unmakeMove() instead of cloning per node.
    PenteGame work = root.clone();

    auto wallStart = std::chrono::steady_clock::now();
    auto [phi, delta] = mid(work, INF, INF);
    auto wallEnd = std::chrono::steady_clock::now();

    Result result;
    result.nodesVisited = nodesVisited_;
    result.elapsedSeconds = std::chrono::duration<double>(wallEnd - wallStart).count();
    result.rootPhi = phi;
    result.rootDelta = delta;
    result.attacker = attacker_;
    if (phi == 0) {
        result.status = Status::PROVEN;
    } else if (delta == 0) {
        result.status = Status::DISPROVEN;
    } else {
        result.status = Status::UNKNOWN;
    }

    if (result.status == Status::PROVEN) {
        buildPrincipalVariation(root, result);
    }
    return result;
}

void PNS::buildPrincipalVariation(const PenteGame &root, Result &result) const {
    PenteGame pos = root.clone();
    constexpr int kMaxPvLength = 400; // safety net; stone count rises every ply so this can't loop forever anyway

    for (int ply = 0; ply < kMaxPvLength && !pos.isGameOver(); ++ply) {
        const std::vector<PenteGame::Move> &moves = pos.getLegalMoves();
        bool isOrNode = (pos.getCurrentPlayer() == result.attacker);

        bool found = false;
        for (const auto &mv : moves) {
            PenteGame child = pos.clone();
            child.makeMove(mv.x, mv.y);
            const Node *entry = lookup(child.getHash());
            if (!entry) continue;

            // At an OR node, the winning move's child (the opponent's AND node)
            // has local delta == 0 (absolute pn == 0, i.e. proven).
            // At an AND node, every child must be proven, so any one with local
            // phi == 0 (absolute pn == 0) continues the line.
            bool childLooksProven = isOrNode ? (entry->delta == 0) : (entry->phi == 0);
            if (childLooksProven) {
                result.principalVariation.push_back(mv);
                pos = std::move(child);
                found = true;
                break;
            }
        }
        if (!found) break; // store entry missing/evicted since the solve finished; stop defensively
    }
}
