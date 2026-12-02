#ifndef PARALLEL_MCTS_HPP
#define PARALLEL_MCTS_HPP

#include "Arena.hpp"
#include "Evaluator.hpp"
#include "PenteGame.hpp"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ============================================================================
// Parallel MCTS with Virtual Loss and Worker Threads
// ============================================================================

class ParallelMCTS {
  public:
    // Reuse enums from single-threaded MCTS
    enum class SolvedStatus : uint8_t {
        UNSOLVED = 0,
        SOLVED_WIN,
        SOLVED_LOSS,
        SOLVED_DRAW   // Proven draw (board full, no legal moves, no winner)
    };
    enum class SearchMode { PUCT };

    // Configuration parameters
    struct Config {
        double explorationConstant;
        int maxIterations = 10000;
        int maxSimulationDepth = 200;
        static constexpr size_t DEFAULT_ARENA_SIZE = 1024 * 1024 * 1024 * 6ull; // 6 GB
        size_t arenaSize = DEFAULT_ARENA_SIZE;

        SearchMode searchMode = SearchMode::PUCT;
        Evaluator *evaluator = nullptr;
        uint32_t seed = 0;

        // Parallel-specific config
        int numWorkerThreads = 4;        // Number of tree traversal threads
        int numEvalThreads = 1;          // Number of evaluation threads
        int evaluationBatchSize = 512;   // Batch size for neural network evaluation
        int queueCapacity = 10000;       // Max size of evaluation queue

        // Dirichlet root noise (self-play exploration). Set alpha=0 to disable.
        float dirichletAlpha   = 0.0f;
        float dirichletEpsilon = 0.25f;

        // Root-only visit floor: before letting PUCT concentrate search as usual,
        // force every not-yet-solved root move to receive at least this many visits,
        // so a move that looks bad on the first few rollouts isn't starved before
        // it's had a fair look. search() adds the floor-filling iterations on top
        // of maxIterations automatically (effective budget becomes
        // maxIterations + minRootVisits * numLegalRootMoves); maxIterations itself
        // still governs the normal refinement phase that follows. 0 = disabled
        // (default, no behavior change).
        int minRootVisits = 0;

        // Canonical-hash transposition sharing (see ThreadSafeNode::canonicalSym):
        // while getMoveCount() <= this, nodes are looked up/shared by canonical
        // (symmetry-folded) hash instead of each being allocated fresh per parent.
        // 0 = disabled. Kept shallow by default -- the board has real D4 symmetry
        // only early on (once stones accumulate asymmetrically it stops paying off),
        // and every lookup here costs an extra shard-mutex acquisition, so going
        // deeper trades hot-path latency for transposition hits that stop existing.
        int canonicalHashDepth = 10;

        Config() : explorationConstant(std::sqrt(2.0)) {}
    };

    // Thread-safe node for parallel tree.
    // Hot/cold layout: hot atomics on cache line 0, mutex on cache line 1,
    // immutable cold fields on cache line 2+.  alignas(64) ensures the arena
    // (which uses alignof(T)) places each node at a cache-line boundary so
    // adjacent nodes' hot sections never share a cache line.
    struct alignas(64) ThreadSafeNode {
        // ---- Hot section (cache line 0): written on every backprop ----
        std::atomic<int32_t> visits{0};
        std::atomic<double> totalValue{0.0};
        std::atomic<int32_t> virtualLosses{0};
        std::atomic<bool> expanded{false};
        std::atomic<bool> evaluated{false};

        // ---- Lock (cache line 1): contended only during node expansion ----
        // alignas(64) inserts implicit padding between the hot atomics above
        // (~22 bytes) and the mutex so they never share a cache line.
        alignas(64) mutable std::mutex nodeSubtreeLock;

        // ---- Cold section (cache line 2+): immutable after creation ----
        // alignas(64) inserts implicit padding after the mutex (whatever its
        // platform size) so cold reads never invalidate hot write cache lines.
        alignas(64) PenteGame::Move move;
        PenteGame::Player player;
        std::atomic<SolvedStatus> solvedStatus{SolvedStatus::UNSOLVED};
        uint64_t positionHash = 0;
        uint16_t childCount = 0;
        uint16_t childCapacity = 0;
        PenteGame::Move *moves = nullptr;
        float *priors = nullptr;
        float value = 0.0f;
        // -1 = moves[] in physical coords; 0-7 = moves[] in canonical coords (see
        // Config::canonicalHashDepth). Only ever written once, at first expand()/
        // prepareRoot(), before the node is published to any other thread -- safe
        // to read without synchronization thereafter. A node reached via canonical
        // sharing may see this node from a *different* physical orientation than
        // the one that set it, so callers must still recompute their own current
        // symmetry fresh each visit (see select()) rather than trust this value
        // for anything beyond "is this node's move list canonical at all".
        int8_t canonicalSym = -1;
        // Atomic so a lazily-created child can be published with release ordering
        // (see select()) and consumed with acquire ordering by readers that don't
        // hold nodeSubtreeLock (the PUCT fast path, selectBestMoveIndex) — without
        // this, a reader could observe a non-null child pointer before the child's
        // constructor (including its embedded mutex) has finished publishing.
        std::atomic<ThreadSafeNode *> *children = nullptr;

        bool isFullyExpanded() const { return expanded.load(); }
        bool isTerminal() const { return solvedStatus.load(std::memory_order_acquire) != SolvedStatus::UNSOLVED; }
    };

    // Evaluation request - node to be evaluated by the NN
    struct EvaluationRequest {
        ThreadSafeNode *node;
        PenteGame gameState;  // Game state at this node
        std::vector<ThreadSafeNode *> searchPath;  // Path from root to this node
    };

    // Evaluation result - after NN evaluation
    struct EvaluationResult {
        ThreadSafeNode *node;
        PenteGame gameState;
        float value;
        std::vector<std::pair<PenteGame::Move, float>> policy;
        std::vector<ThreadSafeNode *> searchPath;
    };

    // Virtual loss manager - tracks virtual losses on nodes during search
    class VirtualLossManager {
      public:
        // Add virtual loss when a node is selected in parallel
        void addVirtualLoss(ThreadSafeNode *node, int32_t amount = 1);

        // Remove virtual loss after backpropagation
        void removeVirtualLoss(ThreadSafeNode *node, int32_t amount = 1);

        // Get effective visit count (accounting for virtual losses)
        int32_t getEffectiveVisits(ThreadSafeNode *node) const;

      private:
        mutable std::mutex statsLock;
    };

    // Thread-safe queue for evaluation requests
    class EvaluationQueue {
      public:
        explicit EvaluationQueue(size_t capacity);

        // Try to push evaluation request (non-blocking)
        bool tryPush(const EvaluationRequest &request);

        // Pop a batch of evaluation requests for NN evaluation
        std::vector<EvaluationRequest> popBatch(size_t batchSize);

        // Check if queue has items
        bool empty() const;

        size_t size() const;

      private:
        mutable std::mutex queueLock;
        std::deque<EvaluationRequest> queue;
        size_t capacity;
    };

    // Thread-safe queue for backpropagation results
    class BackpropagationQueue {
      public:
        // Push evaluation result for backpropagation
        void push(const EvaluationResult &result);

        // Pop one result (non-blocking); returns nullopt if queue is empty
        std::optional<EvaluationResult> tryPop();

        // Pop all pending backpropagation results
        std::vector<EvaluationResult> popAll();

        bool empty() const;

      private:
        mutable std::mutex queueLock;
        std::deque<EvaluationResult> queue;
    };

    // Worker thread pool
    class WorkerPool {
      public:
        WorkerPool(int numWorkerThreads, ParallelMCTS *parent);
        ~WorkerPool();

        void start();
        void stop();
        bool isRunning() const;

        // Blocks until all workers complete naturally or timeout elapses.
        // Returns true if completed, false if timed out.
        bool waitForCompletion(std::chrono::milliseconds timeout = std::chrono::milliseconds(60000));

      private:
        void workerThreadMain(int workerId);

        int numWorkerThreads;
        ParallelMCTS *parent;
        std::vector<std::thread> threads;
        std::atomic<bool> running{false};
        std::atomic<int> completedWorkers{0};
        std::condition_variable completionCv;
        mutable std::mutex poolLock;
        std::mutex completionMutex;
    };

    // Evaluation thread pool
    class EvalPool {
      public:
        EvalPool(int numEvalThreads, ParallelMCTS *parent);
        ~EvalPool();

        void start();
        void stop();
        bool isRunning() const;

      private:
        void evalThreadMain(int evalId);

        int numEvalThreads;
        ParallelMCTS *parent;
        std::vector<std::thread> threads;
        std::atomic<bool> running{false};
        mutable std::mutex poolLock;
    };

    // ========================================================================
    // Main ParallelMCTS Interface
    // ========================================================================

    explicit ParallelMCTS(const Config &config = Config());
    ~ParallelMCTS();

    // Main search interface
    PenteGame::Move search(const PenteGame &game);

    // Get best move from current tree
    PenteGame::Move getBestMove() const;

    // Tree management
    void reset();
    void clearTree();
    void reuseSubtree(const PenteGame::Move &move);
    bool undoSubtree();

    // Statistics and debugging
    int getTotalVisits() const;
    int getTreeSize() const;
    void printStats(double wallTime, double cpuTime = 0.0) const;
    void printBestMoves(int n) const;

    // Top N root moves by visit count (physical coords), most-visited first.
    // Mirrors MCTS::TopMove/getTopMoves.
    struct TopMove {
        PenteGame::Move move;
        int visits;
        double avgValue;
        double puct;
        SolvedStatus solvedStatus;
        float prior;
    };
    std::vector<TopMove> getTopMoves(int topN) const;

    // Single-line JSON object with root/search stats and top moves. For
    // scripted/machine consumption instead of the printStats/printBestMoves text.
    std::string toJSON(double wallTime, int topN = 5) const;

    // Configuration access
    void setConfig(const Config &config);
    const Config &getConfig() const;

    // Tree initialization
    void prepareRoot(const PenteGame &game);
    const ThreadSafeNode *getRoot() const;

    // Worker pool lifecycle (exposed for testing)
    void startWorkerThreads();
    void stopWorkerThreads();

    // Eval pool lifecycle (exposed for testing)
    void startEvalThreads();
    void stopEvalThreads();

    // Queue helpers (exposed for testing)
    void pushEvalRequest(const EvaluationRequest &request);
    std::vector<EvaluationRequest> drainEvalQueue();
    std::vector<EvaluationResult> drainBackpropQueue();

  private:
    // MCTS phases
    ThreadSafeNode *select(ThreadSafeNode *node, PenteGame &game, std::vector<ThreadSafeNode *> &searchPath);
    void expand(ThreadSafeNode *node, const PenteGame &game, float value,
                const std::vector<std::pair<PenteGame::Move, float>> &policy);
    void backpropagate(ThreadSafeNode *node, float value, std::vector<ThreadSafeNode *> &searchPath);

    // Helper methods
    int selectBestMoveIndex(ThreadSafeNode *node, const PenteGame &game) const;
    void injectDirichletNoise();

    // Canonical-hash transposition sharing (Config::canonicalHashDepth). Looks up
    // `hash` in the sharded table; on a miss, allocates a fresh node, publishes it,
    // and returns it. Returns nullptr if the arena is exhausted. Thread-safe: the
    // owning shard's mutex covers the whole find-or-insert, so concurrent callers
    // for the same hash always agree on a single winning node.
    ThreadSafeNode *findOrCreateTranspositionChild(uint64_t hash, const PenteGame::Move &move,
                                                    PenteGame::Player player);

    // Arena allocation
    ThreadSafeNode *allocateNode();
    void initNodeChildren(ThreadSafeNode *node, int capacity);

    // Per-thread slab allocator — eliminates the global arenaMutex_ on the hot path.
    //
    // Each worker thread owns one SlabView: a bump-pointer window into a pre-carved
    // region of the master arena.  Allocations within a slab need no lock.  When a
    // slab is exhausted, refillSlab() acquires arenaMutex_ once to carve a fresh
    // 16 MB chunk from the arena remainder, then releases the lock immediately.
    struct SlabView {
        char *current  = nullptr;
        char *end      = nullptr;
        size_t consumed = 0;  // cumulative bytes handed to callers across all refills

        void *allocateBytes(size_t bytes, size_t alignment) {
            if (!current) return nullptr;
            uintptr_t cur     = reinterpret_cast<uintptr_t>(current);
            uintptr_t aligned = (cur + alignment - 1) & ~(alignment - 1);
            if (aligned + bytes > reinterpret_cast<uintptr_t>(end)) return nullptr;
            current = reinterpret_cast<char *>(aligned + bytes);
            consumed += aligned + bytes - cur;
            return reinterpret_cast<void *>(aligned);
        }
    };

    // Set by each worker thread at entry; nullptr on the main thread unless
    // search() registers slab[0] before calling prepareRoot().
    static thread_local SlabView *tl_slab;

    void  setupSlabs();
    void  refillSlab(SlabView &slab);
    void *allocateFromSlab(size_t bytes, size_t alignment);

    // Member variables
    Config config_;
    std::unique_ptr<Arena> arena_;
    std::unique_ptr<VirtualLossManager> virtualLossManager_;
    std::unique_ptr<EvaluationQueue> evaluationQueue_;
    std::unique_ptr<BackpropagationQueue> backpropagationQueue_;
    std::unique_ptr<WorkerPool> workerPool_;
    std::unique_ptr<EvalPool> evalPool_;

    ThreadSafeNode *root_ = nullptr;
    std::vector<ThreadSafeNode *> reusePath_;  // history of roots for undoSubtree()
    mutable std::mutex treeLock;
    mutable std::mt19937 rng_;

    // Search state
    PenteGame initialGame_;  // Initial game state for workers

    // Root visit floor (Config::minRootVisits) applies only to the first
    // search() call since construction/reset() -- the position the session
    // started on -- not to every position reached afterward via reuseSubtree()
    // or a repeated search on the same position. Re-flooring every move would
    // silently balloon a small requested iteration count on every move played.
    bool rootFloorApplied_ = false;

    // Statistics
    std::atomic<int> totalIterations{0};   // completed backprops across all workers
    std::atomic<int> totalInProgress{0};   // selections claimed across all workers
    std::atomic<int> nodeCount{0};
    std::atomic<bool> arenaExhausted_{false};
    // Set when search()'s own internal wall-clock timeout (see search()'s
    // comment on timeoutMs) fires before the requested iteration budget
    // actually completes - the resulting tree is a real but incomplete
    // sample (e.g. still mid-way through Config::minRootVisits's own
    // floor-filling phase), not the fully-searched result its visit count
    // alone would suggest. See toJSON's own "timedOut" field.
    std::atomic<bool> timedOut_{false};

    mutable std::mutex arenaMutex_;  // Guards arena_ for slab refills and fallback allocation

    // One slab per worker thread + one for the main thread (index 0).
    // Populated by setupSlabs() at the start of search(); cleared by reset().
    std::vector<SlabView> workerSlabs_;

    // Size of each on-demand refill chunk when a slab runs out.
    static constexpr size_t kSlabRefillBytes = 16 * 1024 * 1024;  // 16 MB

    // Canonical-hash transposition table (Config::canonicalHashDepth), sharded to
    // spread lock contention across worker threads instead of one global mutex on
    // a hot path hit near the start of every iteration. Bounded in size: only
    // nodes within canonicalHashDepth plies of the game start are ever inserted,
    // so this never grows across a long search or a long self-play game the way
    // the tree itself does. Cleared alongside the arena in reset()/clearTree() --
    // entries left over from before a reset would otherwise point at memory the
    // arena's bump allocator is free to hand out again.
    struct TranspositionShard {
        std::mutex mutex;
        std::unordered_map<uint64_t, ThreadSafeNode *> map;
    };
    static constexpr size_t kTranspositionShards = 64;
    std::array<TranspositionShard, kTranspositionShards> transpositionShards_;
};

#endif // PARALLEL_MCTS_HPP