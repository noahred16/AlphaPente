#ifndef PNS_HPP
#define PNS_HPP

#include "Evaluator.hpp"
#include "PenteGame.hpp"
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

// Depth-first proof-number search (df-pn) for Pente. Proves or disproves whether
// the side to move at the root (the "attacker") can force a win; a draw counts
// as a disproof. See df-pns.md for the algorithm this implements.
//
// Move generation uses PenteGame::getLegalMoves(), the same dilation-based
// "promising moves" set MCTS/GumbelMCTS already search over, not literal
// full-board legality. A proof is therefore sound within that restricted move
// set rather than over every physically empty square.
class PNS {
  public:
    static constexpr uint32_t INF = 0x7FFFFFFFu; // 2^31 - 1

    struct Config {
        size_t numBuckets = 1 << 21;     // rounded up to a power of two; 4 nodes/bucket
        double timeBudgetSeconds = 10.0; // wall-clock budget; <= 0 means unlimited
        uint64_t maxNodes = 0;           // optional node-count cap; 0 means unlimited
        double epsilon = 0.25;           // 1+epsilon trick (section 5); 0 gives plain df-pn
        // Optional move-ordering hint (df-pns.md section 9: "order threats and
        // captures first"). Not owned - caller keeps it alive for the whole
        // solve(). nullptr (default) reproduces the textbook df-pn tie-break
        // (earliest move-list index wins); set it to break ties among
        // equally-unproven children by whoever evaluator->evaluatePolicy(n)
        // scores highest for the side to move at that node instead, so the
        // search tries the heuristically-best move first rather than
        // whatever arbitrary order PenteGame::getLegalMoves() happens to
        // return. This only ever changes WHICH untried child mid() visits
        // next - the phi/delta arithmetic, thresholds and terminal-value
        // rules are untouched, so it cannot change a PROVEN/DISPROVEN
        // verdict, only how many nodes it takes to reach one.
        Evaluator *evaluator = nullptr;
    };

    enum class Status { PROVEN, DISPROVEN, UNKNOWN };

    struct Result {
        Status status = Status::UNKNOWN;
        uint64_t nodesVisited = 0;
        double elapsedSeconds = 0.0;
        uint32_t rootPhi = 0;
        uint32_t rootDelta = 0;
        PenteGame::Player attacker = PenteGame::NONE;
        std::vector<PenteGame::Move> principalVariation; // populated only when status == PROVEN
    };

    PNS();
    explicit PNS(const Config &config);

    Result solve(const PenteGame &root);

  private:
    struct Node {
        uint64_t key = 0;
        uint32_t phi = 0;
        uint32_t delta = 0;
        uint32_t work = 0; // 0 means the slot is empty
        uint32_t reserved = 0;
    };

    struct ChildVal {
        uint32_t phi = 1;
        uint32_t delta = 1;
    };

    // Upper bound on legal moves at any node (one per board cell) - lets mid()
    // use fixed-size stack arrays instead of a heap allocation per call.
    static constexpr size_t kMaxMoves = PenteGame::BOARD_SIZE * PenteGame::BOARD_SIZE;

    Config config_;
    std::vector<Node> store_;
    size_t bucketMask_;
    uint64_t nodesVisited_ = 0;
    std::chrono::steady_clock::time_point deadline_;
    bool hasDeadline_ = false;
    PenteGame::Player attacker_ = PenteGame::NONE;

    const Node *lookup(uint64_t key) const;
    uint32_t storedWork(uint64_t key) const;
    void save(uint64_t key, uint32_t phi, uint32_t delta, uint64_t start);

    bool budgetExceeded() const;

    // n is mutated in place (make before recursing, unmake after) rather than
    // cloned per node - see PenteGame::makeMoveWithUndo()/unmakeMove().
    std::pair<uint32_t, uint32_t> mid(PenteGame &n, uint32_t thPhi, uint32_t thDelta);

    // Hash of the position after playing mv in n, computed read-only (no
    // clone/makeMove) by replicating PenteGame's capture detection against its
    // public bitboards. Used for the transposition lookup of every candidate
    // move; only the move actually recursed into needs a real clone.
    uint64_t peekChildKey(const PenteGame &n, PenteGame::Move mv) const;

    void buildPrincipalVariation(const PenteGame &root, Result &result) const;

    static uint32_t sumPhi(const ChildVal *child, size_t count);
    static uint32_t grow(uint32_t delta2, double epsilon);
};

#endif // PNS_HPP
