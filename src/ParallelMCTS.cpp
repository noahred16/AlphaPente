#include "ParallelMCTS.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <chrono>
#include <sstream>
#include <unordered_map>

thread_local ParallelMCTS::SlabView *ParallelMCTS::tl_slab = nullptr;

// ============================================================================
// VirtualLossManager Implementation
// ============================================================================

void ParallelMCTS::VirtualLossManager::addVirtualLoss(ThreadSafeNode *node, int32_t amount) {
    if (!node) return;
    node->virtualLosses.fetch_add(amount, std::memory_order_relaxed);
}

void ParallelMCTS::VirtualLossManager::removeVirtualLoss(ThreadSafeNode *node, int32_t amount) {
    if (!node) return;
    node->virtualLosses.fetch_sub(amount, std::memory_order_relaxed);
}

int32_t ParallelMCTS::VirtualLossManager::getEffectiveVisits(ThreadSafeNode *node) const {
    if (!node) return 0;
    // Effective visits accounts for virtual losses to reduce PUCT value during search
    int32_t actual = node->visits.load(std::memory_order_relaxed);
    int32_t virtual_losses = node->virtualLosses.load(std::memory_order_relaxed);
    return actual + virtual_losses;
}

// ============================================================================
// EvaluationQueue Implementation
// ============================================================================

ParallelMCTS::EvaluationQueue::EvaluationQueue(size_t capacity) : capacity(capacity) {}

bool ParallelMCTS::EvaluationQueue::tryPush(const EvaluationRequest &request) {
    std::lock_guard<std::mutex> lock(queueLock);
    if (queue.size() >= capacity) {
        return false;  // Queue is full
    }
    queue.push_back(request);
    return true;
}

std::vector<ParallelMCTS::EvaluationRequest> ParallelMCTS::EvaluationQueue::popBatch(size_t batchSize) {
    std::lock_guard<std::mutex> lock(queueLock);
    std::vector<EvaluationRequest> batch;
    batch.reserve(std::min(batchSize, queue.size()));

    while (!queue.empty() && batch.size() < batchSize) {
        batch.push_back(queue.front());
        queue.pop_front();
    }
    return batch;
}

bool ParallelMCTS::EvaluationQueue::empty() const {
    std::lock_guard<std::mutex> lock(queueLock);
    return queue.empty();
}

size_t ParallelMCTS::EvaluationQueue::size() const {
    std::lock_guard<std::mutex> lock(queueLock);
    return queue.size();
}

// ============================================================================
// BackpropagationQueue Implementation
// ============================================================================

void ParallelMCTS::BackpropagationQueue::push(const EvaluationResult &result) {
    std::lock_guard<std::mutex> lock(queueLock);
    queue.push_back(result);
}

std::vector<ParallelMCTS::EvaluationResult> ParallelMCTS::BackpropagationQueue::popAll() {
    std::lock_guard<std::mutex> lock(queueLock);
    std::vector<EvaluationResult> results(queue.begin(), queue.end());
    queue.clear();
    return results;
}

std::optional<ParallelMCTS::EvaluationResult> ParallelMCTS::BackpropagationQueue::tryPop() {
    std::lock_guard<std::mutex> lock(queueLock);
    if (queue.empty()) return std::nullopt;
    EvaluationResult result = std::move(queue.front());
    queue.pop_front();
    return result;
}

bool ParallelMCTS::BackpropagationQueue::empty() const {
    std::lock_guard<std::mutex> lock(queueLock);
    return queue.empty();
}

// ============================================================================
// Per-Thread Slab Allocator
// ============================================================================

void ParallelMCTS::setupSlabs() {
    if (!workerSlabs_.empty()) return;

    int numSlabs = config_.numWorkerThreads + 1;  // +1 for main thread (index 0)
    // Divide the arena into (numSlabs + 1) equal shares: numSlabs initial slabs +
    // one share left as the fallback/refill pool at the tail of the arena.
    size_t slabBytes = (arena_->totalSize() / static_cast<size_t>(numSlabs + 1)) & ~size_t(63);
    if (slabBytes == 0) throw std::bad_alloc();

    workerSlabs_.resize(numSlabs);
    for (int i = 0; i < numSlabs; ++i) {
        void *mem = arena_->allocateBytes(slabBytes, 64);
        if (!mem) throw std::bad_alloc();
        char *ptr          = reinterpret_cast<char *>(mem);
        workerSlabs_[i].current = ptr;
        workerSlabs_[i].end     = ptr + slabBytes;
    }
    // The remaining ~1/(numSlabs+1) of the arena is the fallback pool consumed by
    // refillSlab() and direct-fallback allocations, accessed only under arenaMutex_.
}

void ParallelMCTS::refillSlab(SlabView &slab) {
    std::lock_guard<std::mutex> lock(arenaMutex_);
    void *chunk = arena_->allocateBytes(kSlabRefillBytes, 64);
    if (chunk) {
        char *ptr   = reinterpret_cast<char *>(chunk);
        slab.current = ptr;
        slab.end     = ptr + kSlabRefillBytes;
    }
    // If chunk is nullptr the arena is fully exhausted; slab stays empty and the
    // caller falls through to the direct-fallback path (which will also return nullptr).
}

void *ParallelMCTS::allocateFromSlab(size_t bytes, size_t alignment) {
    if (tl_slab) {
        void *ptr = tl_slab->allocateBytes(bytes, alignment);
        if (ptr) return ptr;
        // Hot-path slab exhausted — carve a fresh chunk from the fallback pool.
        refillSlab(*tl_slab);
        ptr = tl_slab->allocateBytes(bytes, alignment);
        if (ptr) return ptr;
    }
    // No slab registered (main thread without search() setup, or arena fully exhausted).
    std::lock_guard<std::mutex> lock(arenaMutex_);
    return arena_->allocateBytes(bytes, alignment);
}

// ============================================================================
// WorkerPool Implementation
// ============================================================================

ParallelMCTS::WorkerPool::WorkerPool(int numWorkerThreads, ParallelMCTS *parent)
    : numWorkerThreads(numWorkerThreads), parent(parent) {}

ParallelMCTS::WorkerPool::~WorkerPool() {
    stop();
}

void ParallelMCTS::WorkerPool::start() {
    std::lock_guard<std::mutex> lock(poolLock);
    if (running) return;

    completedWorkers = 0;
    running = true;
    threads.clear();
    for (int i = 0; i < numWorkerThreads; ++i) {
        threads.emplace_back(&WorkerPool::workerThreadMain, this, i);
    }
}

bool ParallelMCTS::WorkerPool::waitForCompletion(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(completionMutex);
    return completionCv.wait_for(lock, timeout, [this] {
        return completedWorkers.load() == numWorkerThreads;
    });
}

void ParallelMCTS::WorkerPool::stop() {
    {
        std::lock_guard<std::mutex> lock(poolLock);
        running = false;
    }

    for (auto &thread : threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    threads.clear();
}

bool ParallelMCTS::WorkerPool::isRunning() const {
    std::lock_guard<std::mutex> lock(poolLock);
    return running;
}

void ParallelMCTS::WorkerPool::workerThreadMain(int workerId) {
    // Register this thread's slab (index 0 is reserved for the main thread).
    // Guard against tests that start workers without calling search() first.
    int slabIndex = workerId + 1;
    if (slabIndex < static_cast<int>(parent->workerSlabs_.size())) {
        ParallelMCTS::tl_slab = &parent->workerSlabs_[slabIndex];
    }

    // Cache root and initial game state once — both are written in prepareRoot()
    // before any worker starts and are never modified during search, so reading
    // them here without a lock is safe (happens-before via thread start).
    ThreadSafeNode *const root     = parent->root_;
    const PenteGame        rootGame = parent->initialGame_;

    if (!root) {
        // Should never happen, but guard defensively.
        if (completedWorkers.fetch_add(1) + 1 == numWorkerThreads)
            completionCv.notify_one();
        return;
    }

    PenteGame workerGame;
    int maxIterations = parent->config_.maxIterations;

    try {
    while (running) {
        // PHASE 1: Claim an iteration slot and select a leaf.
        //
        // In single-worker queue mode the worker runs Phase 1 orders-of-magnitude
        // faster than eval threads can return results, so it exhausts all iteration
        // slots before a single backprop fires — every popular node accumulates
        // hundreds of VLs, forcing near-uniform exploration and very soft policy
        // targets. Cap in-flight to one batch-worth to prevent this.
        //
        // Multi-worker mode does NOT need the cap: each worker alternates Phase 1
        // and Phase 2, the workers collectively drain the backprop queue faster,
        // and — critically — VLs are *intentional* in parallel search to discourage
        // workers from piling onto the same path.
        bool claimSlot = true;
        if (parent->config_.numEvalThreads > 0 && parent->config_.numWorkerThreads == 1) {
            int inFlight = parent->totalInProgress.load(std::memory_order_relaxed)
                         - parent->totalIterations.load(std::memory_order_relaxed);
            claimSlot = (inFlight < parent->config_.evaluationBatchSize);
        }

        if (claimSlot) {
        int slot = parent->totalInProgress.fetch_add(1, std::memory_order_relaxed);
        if (slot < maxIterations) {
            std::vector<ThreadSafeNode *> searchPath;

            workerGame.syncFrom(rootGame);
            searchPath.push_back(root);
            ThreadSafeNode *leaf = parent->select(root, workerGame, searchPath);

            if (parent->config_.numEvalThreads == 0) {
                // Inline mode: evaluate, expand, and backprop in this worker.
                // No queue round-trip — eliminates pipeline overhead when the
                // evaluator is cheap (CPU heuristic).

                // If the game is already over, the previous mover won.
                // Use +1.0f directly rather than calling the evaluator, which reads
                // board features (e.g. open fours that no longer matter) and returns
                // the wrong sign for terminal positions.
                float value;
                if (workerGame.isGameOver()) {
                    value = 1.0f;
                } else {
                    value = parent->config_.evaluator->evaluateValue(workerGame);
                }

                auto  policy = parent->config_.evaluator->evaluatePolicy(workerGame);
                parent->expand(leaf, workerGame, value, policy);
                parent->backpropagate(leaf, value, searchPath);
                parent->totalIterations.fetch_add(1, std::memory_order_relaxed);
            } else {
                // Queue mode: hand off to eval thread; backprop happens in Phase 2.
                //
                // Bug fix: newly-allocated terminal nodes have solvedStatus=UNSOLVED
                // even though the game is already over. Without this check they would
                // be sent to the NN evaluator, which returns an arbitrary float instead
                // of ±1, corrupting the backpropagated value. Mirror the inline-mode
                // isGameOver() fast-path here.
                if (workerGame.isGameOver()) {
                    bool expected = false;
                    if (leaf->evaluated.compare_exchange_strong(
                            expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        parent->expand(leaf, workerGame, 1.0f, {});
                    }
                    parent->backpropagate(leaf, 1.0f, searchPath);
                    parent->totalIterations.fetch_add(1, std::memory_order_relaxed);
                } else {
                    auto leafStatus = leaf->solvedStatus.load(std::memory_order_acquire);
                    if (leafStatus != SolvedStatus::UNSOLVED) {
                        // Leaf is already proved (SOLVED_WIN/LOSS marked by select() or a prior
                        // backprop). Backprop directly — no eval round-trip needed.
                        // SOLVED_WIN: player who moved into leaf wins → value +1.0f.
                        // SOLVED_LOSS: player who moved into leaf loses → value -1.0f.
                        float value = (leafStatus == SolvedStatus::SOLVED_WIN) ? 1.0f : -1.0f;
                        parent->backpropagate(leaf, value, searchPath);
                        parent->totalIterations.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        // Atomically claim the leaf so only one worker evaluates it.
                        // Without this, multiple workers select the same unexpanded leaf
                        // (it stays expanded=false until the batch round-trip completes),
                        // push it N times, and burn all iteration slots on ~49 nodes.
                        bool expected = false;
                        if (leaf->evaluated.compare_exchange_strong(
                                expected, true,
                                std::memory_order_acq_rel, std::memory_order_relaxed)) {
                            EvaluationRequest request;
                            request.node       = leaf;
                            request.gameState  = workerGame;
                            request.searchPath = searchPath;
                            if (!parent->evaluationQueue_->tryPush(request)) {
                                // Queue full — un-claim and remove VLs applied during descent
                                leaf->evaluated.store(false, std::memory_order_release);
                                parent->totalInProgress.fetch_sub(1, std::memory_order_relaxed);
                                for (auto *n : searchPath)
                                    if (n->virtualLosses.load(std::memory_order_relaxed) > 0)
                                        parent->virtualLossManager_->removeVirtualLoss(n);
                            }
                        } else {
                            // Another worker already claimed this leaf — release slot and
                            // remove VLs applied during descent to prevent permanent VL leak.
                            // With negative Q values (sign convention), leaked VLs dilute Q
                            // toward 0, making bad moves appear better than good ones.
                            parent->totalInProgress.fetch_sub(1, std::memory_order_relaxed);
                            for (auto *n : searchPath)
                                if (n->virtualLosses.load(std::memory_order_relaxed) > 0)
                                    parent->virtualLossManager_->removeVirtualLoss(n);
                        }
                    }
                }
            }
        } else {
            parent->totalInProgress.fetch_sub(1, std::memory_order_relaxed);
        }
        } // claimSlot

        // PHASE 2 (queue mode only): pull one backprop result per loop iteration.
        // In single-worker mode the in-flight cap above stalls Phase 1 once the cap
        // is hit, so the worker drains one result here and unblocks. In multi-worker
        // mode N workers drain concurrently — no cap needed, eval threads stay fed.
        if (parent->config_.numEvalThreads > 0) {
            auto result = parent->backpropagationQueue_->tryPop();
            if (result.has_value()) {
                parent->expand(result->node, result->gameState, result->value, result->policy);
                parent->backpropagate(result->node, result->value, result->searchPath);
                parent->totalIterations.fetch_add(1, std::memory_order_relaxed);
            }
        }

        if (parent->totalIterations.load(std::memory_order_relaxed) >= maxIterations ||
            root->isTerminal() ||
            parent->arenaExhausted_.load(std::memory_order_relaxed))
            break;

        std::this_thread::yield();
    }
    } catch (const std::exception &e) {
        std::cerr << "Worker " << workerId << " caught exception: " << e.what() << "\n";
    } catch (...) {
        std::cerr << "Worker " << workerId << " caught unknown exception\n";
    }

    ParallelMCTS::tl_slab = nullptr;  // unregister before signaling completion

    if (completedWorkers.fetch_add(1) + 1 == numWorkerThreads) {
        completionCv.notify_one();
    }
}

// ============================================================================
// EvalPool Implementation
// ============================================================================

ParallelMCTS::EvalPool::EvalPool(int numEvalThreads, ParallelMCTS *parent)
    : numEvalThreads(numEvalThreads), parent(parent) {}

ParallelMCTS::EvalPool::~EvalPool() {
    stop();
}

void ParallelMCTS::EvalPool::start() {
    std::lock_guard<std::mutex> lock(poolLock);
    if (running) return;

    running = true;
    threads.clear();
    for (int i = 0; i < numEvalThreads; ++i) {
        threads.emplace_back(&EvalPool::evalThreadMain, this, i);
    }
}

void ParallelMCTS::EvalPool::stop() {
    {
        std::lock_guard<std::mutex> lock(poolLock);
        running = false;
    }
    for (auto &thread : threads) {
        if (thread.joinable()) thread.join();
    }
    threads.clear();
}

bool ParallelMCTS::EvalPool::isRunning() const {
    std::lock_guard<std::mutex> lock(poolLock);
    return running;
}

void ParallelMCTS::EvalPool::evalThreadMain(int /*evalId*/) {
    int batchCount = 0;
    // ~10 prints per run: interval in real (non-empty) batches
    int printEvery = std::max(1, parent->config_.maxIterations / parent->config_.evaluationBatchSize / 10);
    while (running) {
        auto batch = parent->evaluationQueue_->popBatch(parent->config_.evaluationBatchSize);

        if (!batch.empty()) {
            // if (++batchCount % printEvery == 0)
            //     fprintf(stderr, "[eval] queue=%zu batch=%zu\n",
            //             parent->evaluationQueue_->size(), batch.size());
            std::vector<PenteGame> games;
            games.reserve(batch.size());
            for (const auto &req : batch)
                games.push_back(req.gameState);

            auto evalResults = parent->config_.evaluator->evaluateBatch(games);

            for (size_t i = 0; i < batch.size(); i++) {
                EvaluationResult result;
                result.node       = batch[i].node;
                result.gameState  = batch[i].gameState;
                result.searchPath = batch[i].searchPath;
                result.policy     = std::move(evalResults[i].first);
                result.value      = evalResults[i].second;
                parent->backpropagationQueue_->push(result);
            }
        } else {
            std::this_thread::yield();
        }
    }
}

// ============================================================================
// ParallelMCTS Main Implementation
// ============================================================================

ParallelMCTS::ParallelMCTS(const Config &config) : config_(config) {
    // Initialize arena
    arena_ = std::make_unique<Arena>(config_.arenaSize);

    // Initialize queues and managers
    virtualLossManager_ = std::make_unique<VirtualLossManager>();
    evaluationQueue_ = std::make_unique<EvaluationQueue>(config_.queueCapacity);
    backpropagationQueue_ = std::make_unique<BackpropagationQueue>();

    // Initialize worker and eval pools
    workerPool_ = std::make_unique<WorkerPool>(config_.numWorkerThreads, this);
    evalPool_ = std::make_unique<EvalPool>(config_.numEvalThreads, this);

    // Seed RNG
    if (config_.seed != 0) {
        rng_.seed(config_.seed);
    } else {
        std::random_device rd;
        rng_.seed(rd());
    }
}

ParallelMCTS::~ParallelMCTS() {
    if (evalPool_) evalPool_->stop();
    if (workerPool_) workerPool_->stop();
}

PenteGame::Move ParallelMCTS::search(const PenteGame &game) {
    totalIterations = 0;
    totalInProgress = 0;
    timedOut_.store(false, std::memory_order_relaxed);
    setupSlabs();
    tl_slab = &workerSlabs_[0];  // main thread uses slab 0 during prepareRoot
    prepareRoot(game);
    if (config_.dirichletAlpha > 0.0f)
        injectDirichletNoise();
    tl_slab = nullptr;

    // Root visit floor: applies only once per session (see rootFloorApplied_).
    // On that first call, temporarily inflate the iteration budget by exactly
    // the deficit needed to bring every not-yet-solved root child up to
    // config_.minRootVisits (selectBestMoveIndex() enforces the floor itself);
    // restored below so callers inspecting config_ afterward still see the
    // value they set.
    int requestedMaxIterations = config_.maxIterations;
    if (config_.minRootVisits > 0 && root_ && !rootFloorApplied_) {
        int deficit = 0;
        for (int i = 0; i < root_->childCapacity; ++i) {
            ThreadSafeNode *child = root_->children[i].load(std::memory_order_acquire);
            if (child && child->solvedStatus.load(std::memory_order_acquire) != SolvedStatus::UNSOLVED)
                continue;  // proven subtree: floor already moot
            int32_t visits = child ? virtualLossManager_->getEffectiveVisits(child) : 0;
            if (visits < config_.minRootVisits)
                deficit += config_.minRootVisits - visits;
        }
        config_.maxIterations = requestedMaxIterations + deficit;
        rootFloorApplied_ = true;
    }

    if (config_.numEvalThreads > 0) evalPool_->start();
    workerPool_->start();

    // Scale timeout with iteration count: assume at least 2k iters/sec for the
    // heuristic evaluator (plenty of real margin there in practice - measured
    // heuristic throughput is in the tens of thousands/sec, see
    // api/tasks/book.py's own SEARCH_LEVEL_ITERATIONS benchmarks, so this
    // ceiling essentially never binds for it), but only 250/sec
    // (config_.numEvalThreads > 0 - set only when an NN evaluator is in use,
    // see apps/Pente.cpp) - a small fraction of that floor, not the same one.
    // The NN evaluator's own idle-machine throughput was measured at
    // ~2.4k/sec (pente_v1_medium, 64ch/3rb), but a deep, well-developed book
    // position can have dozens of legal root moves, and
    // Config::minRootVisits's own deficit-inflated NN_DEEP-sized searches
    // (hundreds of thousands to low millions of iterations, once every legal
    // root move needs its own floor) still timed out under real worker load
    // even at a 500/sec margin (a prior bump from the original 1k/sec) -
    // confirmed not actually stuck via celery's own result backend: the same
    // leaf's two most recent attempts both ran to that exact ceiling 32
    // minutes apart and got discarded, a hair short of whatever real
    // completion needed under worker-load GPU contention. Halving the
    // assumed throughput again gives real headroom for that case too,
    // without touching the heuristic path's (already huge) margin.
    // 3-minute minimum either way so a heavier model or a large reused tree
    // doesn't spuriously cut off a small interactive request. This is a
    // safety-net ceiling, not an expected duration - a real search finishes
    // well before hitting it.
    long long itersPerSec = config_.numEvalThreads > 0 ? 250LL : 2000LL;
    auto timeoutMs = std::chrono::milliseconds(std::max(
        180000LL, static_cast<long long>(config_.maxIterations) * 1000LL / itersPerSec));
    bool completed = workerPool_->waitForCompletion(timeoutMs);
    if (!completed) {
        std::cerr << "Warning: parallel MCTS search timed out\n";
        timedOut_.store(true, std::memory_order_relaxed);
    }

    workerPool_->stop();
    if (config_.numEvalThreads > 0) {
        evalPool_->stop();
        // Drain both queues so stale items from an early-terminated search never
        // carry over into the next call.  Leftover eval requests would be processed
        // immediately by the fresh eval threads on the next search() call, causing a
        // burst of concurrent NN forward passes and stale backprops into the new tree.
        drainEvalQueue();
        drainBackpropQueue();
    }

    // If search terminated early because a WIN was proved, credit the remaining
    // iterations to that child so its visit count reflects how strongly we back it.
    if (root_ && root_->isTerminal()) {
        int32_t remaining = config_.maxIterations - totalIterations.load(std::memory_order_relaxed);
        if (remaining > 0) {
            for (int i = 0; i < root_->childCapacity; ++i) {
                ThreadSafeNode *child = root_->children[i];
                if (!child) continue;
                if (child->solvedStatus.load(std::memory_order_relaxed) == SolvedStatus::SOLVED_WIN) {
                    child->visits.fetch_add(remaining, std::memory_order_relaxed);
                    // totalValue: each remaining iter would have backpropped +1.0f
                    float prev = child->totalValue.load(std::memory_order_relaxed);
                    child->totalValue.store(prev + static_cast<float>(remaining),
                                           std::memory_order_relaxed);
                    break;
                }
            }
        }
    }

    config_.maxIterations = requestedMaxIterations;
    return getBestMove();
}

void ParallelMCTS::injectDirichletNoise() {
    if (!root_ || root_->childCapacity == 0) return;

    int cap = root_->childCapacity;
    std::gamma_distribution<float> gamma(config_.dirichletAlpha, 1.0f);

    std::vector<float> noise(cap);
    float sum = 0.0f;
    for (int i = 0; i < cap; i++) {
        noise[i] = gamma(rng_);
        sum += noise[i];
    }
    if (sum < 1e-8f) return;

    float eps = config_.dirichletEpsilon;
    for (int i = 0; i < cap; i++)
        root_->priors[i] = (1.0f - eps) * root_->priors[i] + eps * (noise[i] / sum);
}

void ParallelMCTS::prepareRoot(const PenteGame &game) {
    initialGame_ = game;

    std::lock_guard<std::mutex> lock(treeLock);

    if (root_ && root_->positionHash == game.getHash()) {
        return;  // reuse existing tree for same position
    }

    root_ = allocateNode();
    root_->player = game.getCurrentPlayer();
    root_->positionHash = game.getHash();

    auto policy = config_.evaluator->evaluatePolicy(game);
    root_->value = config_.evaluator->evaluateValue(game);

    int capacity = static_cast<int>(policy.size());
    initNodeChildren(root_, capacity);

    root_->moves  = static_cast<PenteGame::Move *>(
        allocateFromSlab(sizeof(PenteGame::Move) * capacity, alignof(PenteGame::Move)));
    root_->priors = static_cast<float *>(
        allocateFromSlab(sizeof(float) * capacity, alignof(float)));

    for (int i = 0; i < capacity; ++i) {
        root_->moves[i] = policy[i].first;
        root_->priors[i] = policy[i].second;
    }

    // Root is populated here rather than via expand() (no leaf/eval round-trip
    // needed for it), so it needs its own copy of expand()'s canonicalization.
    bool useCanonical = (config_.canonicalHashDepth > 0 &&
                          game.getMoveCount() <= config_.canonicalHashDepth);
    if (useCanonical) {
        int canonSym = -1;
        game.getCanonicalHash(canonSym);
        const auto &zob = Zobrist::instance();
        for (int i = 0; i < capacity; ++i) {
            int cx, cy;
            zob.applySymToMove(canonSym, root_->moves[i].x, root_->moves[i].y, cx, cy);
            root_->moves[i] = PenteGame::Move(cx, cy);
        }
        root_->canonicalSym = static_cast<int8_t>(canonSym);
    }

    root_->childCount = static_cast<uint16_t>(capacity);
    root_->expanded = true;
    root_->evaluated = true;
}

const ParallelMCTS::ThreadSafeNode *ParallelMCTS::getRoot() const {
    return root_;
}

void ParallelMCTS::startWorkerThreads() {
    workerPool_->start();
}

void ParallelMCTS::stopWorkerThreads() {
    workerPool_->stop();
}

std::vector<ParallelMCTS::EvaluationRequest> ParallelMCTS::drainEvalQueue() {
    return evaluationQueue_->popBatch(evaluationQueue_->size());
}

void ParallelMCTS::startEvalThreads() {
    evalPool_->start();
}

void ParallelMCTS::stopEvalThreads() {
    evalPool_->stop();
}

void ParallelMCTS::pushEvalRequest(const EvaluationRequest &request) {
    evaluationQueue_->tryPush(request);
}

std::vector<ParallelMCTS::EvaluationResult> ParallelMCTS::drainBackpropQueue() {
    return backpropagationQueue_->popAll();
}

PenteGame::Move ParallelMCTS::getBestMove() const {
    if (!root_ || root_->childCapacity == 0) return PenteGame::Move{-1, -1};

    int bestIndex = -1;
    int32_t bestVisits = -1;
    int winIndex = -1;

    for (int i = 0; i < root_->childCapacity; ++i) {
        ThreadSafeNode *child = root_->children[i];
        if (child == nullptr) continue;

        if (child->solvedStatus.load(std::memory_order_relaxed) == SolvedStatus::SOLVED_WIN) {
            winIndex = i;
            break;
        }

        int32_t visits = child->visits.load(std::memory_order_relaxed);
        if (visits > bestVisits) {
            bestVisits = visits;
            bestIndex = i;
        }
    }

    if (winIndex >= 0) bestIndex = winIndex;
    if (bestIndex < 0) return PenteGame::Move{-1, -1};

    PenteGame::Move move = root_->moves[bestIndex];
    // root_->moves[] is in canonical coords when root_->canonicalSym >= 0 --
    // un-rotate back to physical coords before returning to the caller.
    if (root_->canonicalSym >= 0) {
        int rootSym = -1;
        initialGame_.getCanonicalHash(rootSym);
        int px, py;
        Zobrist::instance().applyInverseSym(rootSym, move.x, move.y, px, py);
        return PenteGame::Move(px, py);
    }
    return move;
}

void ParallelMCTS::reset() {
    std::lock_guard<std::mutex> lock(treeLock);
    if (arena_) arena_->reset();
    workerSlabs_.clear();  // slabs are views into arena_; cleared with it
    reusePath_.clear();
    root_ = nullptr;
    nodeCount = 0;
    totalIterations = 0;
    totalInProgress = 0;
    arenaExhausted_.store(false, std::memory_order_relaxed);
    // rootFloorApplied_ is intentionally NOT cleared here: reset() also fires
    // from reuseSubtree()'s "move wasn't already an expanded candidate" fallback,
    // which happens mid-session any time a played move falls outside the tree's
    // existing root children -- not the deliberate start of a new session.

    // Transposition entries point into the arena just reset above; leaving them
    // would let a later search reuse them as if they were live nodes over memory
    // the bump allocator is now free to hand out to something else.
    for (auto &shard : transpositionShards_) {
        std::lock_guard<std::mutex> shardLock(shard.mutex);
        shard.map.clear();
    }
}

void ParallelMCTS::clearTree() {
    reset();
}

void ParallelMCTS::reuseSubtree(const PenteGame::Move &move) {
    if (!root_) return;

    // root_->moves[] may be in canonical coords; convert the physical query move
    // to match before searching for it.
    PenteGame::Move searchMove = move;
    if (root_->canonicalSym >= 0) {
        int rootSym = -1;
        initialGame_.getCanonicalHash(rootSym);
        int cx, cy;
        Zobrist::instance().applySymToMove(rootSym, move.x, move.y, cx, cy);
        searchMove = PenteGame::Move(cx, cy);
    }

    for (int i = 0; i < root_->childCapacity; ++i) {
        if (root_->moves[i].x == searchMove.x && root_->moves[i].y == searchMove.y) {
            ThreadSafeNode *child = root_->children[i];
            if (child) {
                reusePath_.push_back(root_);
                root_ = child;
                return;
            }
            break;
        }
    }
    // Child not found or not yet visited — start fresh.
    reset();
}

bool ParallelMCTS::undoSubtree() {
    if (reusePath_.empty()) return false;
    root_ = reusePath_.back();
    reusePath_.pop_back();
    return true;
}

int ParallelMCTS::getTotalVisits() const {
    if (!root_) return 0;
    return root_->visits.load(std::memory_order_relaxed);
}

int ParallelMCTS::getTreeSize() const {
    return nodeCount.load(std::memory_order_relaxed);
}

void ParallelMCTS::printStats(double wallTime, double /*cpuTime*/) const {
    int iters = totalIterations.load();
    int totalVisits = getTotalVisits();
    double itersPerSec = wallTime > 0.0 ? iters / wallTime : 0.0;
    std::cout << "=== Parallel MCTS Stats ===" << std::endl;
    std::cout << "Total Iterations: " << totalVisits << std::endl;
    std::cout << "Iterations (this run): " << iters << std::endl;
    std::cout << "Wall Time: " << wallTime << "s" << std::endl;
    std::cout << "Throughput (Wall): " << static_cast<int>(itersPerSec) << " iters/sec" << std::endl;
    std::cout << "Evaluation Queue Size: " << evaluationQueue_->size() << std::endl;
    int nodes = nodeCount.load();
    std::cout << "Nodes Created: " << nodes << "\n";
    if (arena_) {
        double totalGB = arena_->totalSize() / (1024.0 * 1024.0 * 1024.0);

        // Sum actual bytes consumed by node allocations within each slab.
        // arena_->bytesUsed() only reflects the watermark from upfront slab setup
        // (all slabs are pre-carved at search() time), so it doesn't reflect real usage.
        size_t slabConsumed = 0;
        for (const auto &slab : workerSlabs_) slabConsumed += slab.consumed;
        // Fallback pool: arena bytes that went to on-demand refill chunks (not initial slabs).
        size_t numSlabs    = workerSlabs_.size();
        size_t slabBytes   = numSlabs > 0 ? (arena_->totalSize() / (numSlabs + 1)) & ~size_t(63) : 0;
        size_t slabReserve = numSlabs * slabBytes;
        size_t fallbackUsed = arena_->bytesUsed() > slabReserve ? arena_->bytesUsed() - slabReserve : 0;
        double actualMB  = (slabConsumed + fallbackUsed) / (1024.0 * 1024.0);
        double capacityMB = totalGB * 1024.0;
        std::cout << "Arena: " << std::fixed << std::setprecision(1)
                  << actualMB << " MB used / " << totalGB << " GB capacity ("
                  << std::setprecision(1) << (100.0 * actualMB / capacityMB) << "%)";
        if (arenaExhausted_.load(std::memory_order_relaxed))
            std::cout << " -- EXHAUSTED: search stopped early (raise ARENA_SIZE_GB)";
        std::cout << "\n";
        if (nodes > 0)
            std::cout << "Avg bytes/node: " << static_cast<size_t>((slabConsumed + fallbackUsed) / nodes) << "\n";
    }
    if (root_) {
        auto status = root_->solvedStatus.load(std::memory_order_relaxed);
        std::cout << "Solved status: "
                  << (status == SolvedStatus::SOLVED_WIN    ? "SOLVED_WIN - All moves lead to a loss"
                      : status == SolvedStatus::SOLVED_LOSS ? "SOLVED_LOSS - At least one move leads to a win"
                      : status == SolvedStatus::SOLVED_DRAW ? "SOLVED_DRAW - Best play leads to a draw"
                                                             : "Unsolved")
                  << "\n";
    }
}

void ParallelMCTS::printBestMoves(int n) const {
    if (!root_ || root_->childCapacity == 0) return;

    // Collect and sort: SOLVED_WIN first, then UNSOLVED by visits (ties
    // broken by avgValue - see getTopMoves's own comparator for why),
    // SOLVED_LOSS last
    struct Entry {
        int index;
        int32_t visits;
        double avgValue;
        SolvedStatus status;
    };
    std::vector<Entry> entries;
    entries.reserve(root_->childCapacity);
    for (int i = 0; i < root_->childCapacity; ++i) {
        const ThreadSafeNode *child = root_->children[i];
        if (!child) continue;
        int32_t visits = child->visits.load(std::memory_order_relaxed);
        double avgValue = visits > 0 ? child->totalValue.load(std::memory_order_relaxed) / visits : 0.0;
        entries.push_back({i, visits, avgValue, child->solvedStatus.load(std::memory_order_relaxed)});
    }
    std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) {
        auto rank = [](SolvedStatus s) {
            return s == SolvedStatus::SOLVED_WIN  ? 0 :
                   s == SolvedStatus::UNSOLVED     ? 1 : 2;
        };
        int ra = rank(a.status), rb = rank(b.status);
        if (ra != rb) return ra < rb;
        if (a.visits != b.visits) return a.visits > b.visits;
        return a.avgValue > b.avgValue;
    });

    int show = std::min(n, static_cast<int>(entries.size()));

    // Move label: skip 'I' to match board notation
    auto moveLabel = [](int x, int y) -> std::string {
        char col = static_cast<char>('A' + x);
        if (col >= 'I') col++;
        return std::string(1, col) + std::to_string(y + 1);
    };

    double sqrtRootVisits = std::sqrt(static_cast<double>(root_->visits.load(std::memory_order_relaxed)));
    double c = config_.explorationConstant;

    // Precompute physical-coord translation for canonical root moves.
    int rootSym = -1;
    if (root_->canonicalSym >= 0) {
        initialGame_.getCanonicalHash(rootSym);
    }

    std::cout << "\n=== Top " << show << " Moves of " << entries.size() << " Considered ===\n";
    std::cout << std::setw(6)  << "Move"
              << std::setw(10) << "Visits"
              << std::setw(10) << "Prior"
              << std::setw(10) << "Avg Val"
              << std::setw(10) << "PUCT"
              << std::setw(10) << "Status"
              << "\n";
    std::cout << std::string(56, '-') << "\n";

    std::cout << std::fixed;
    for (int k = 0; k < show; ++k) {
        int i = entries[k].index;
        const ThreadSafeNode *child = root_->children[i];
        int32_t visits = child->visits.load(std::memory_order_relaxed);
        double  avgVal = visits > 0
            ? child->totalValue.load(std::memory_order_relaxed) / visits
            : 0.0;
        auto childStatus = child->solvedStatus.load(std::memory_order_relaxed);
        const char *status =
            childStatus == SolvedStatus::SOLVED_WIN  ? "WIN"  :
            childStatus == SolvedStatus::SOLVED_LOSS ? "LOSS" :
            childStatus == SolvedStatus::SOLVED_DRAW ? "DRAW" : "-";
        double puct = childStatus == SolvedStatus::SOLVED_WIN  ?  std::numeric_limits<double>::infinity() :
                      (childStatus == SolvedStatus::SOLVED_LOSS || childStatus == SolvedStatus::SOLVED_DRAW)
                          ? -std::numeric_limits<double>::infinity() :
                      avgVal + c * root_->priors[i] * sqrtRootVisits / (1.0 + visits);

        PenteGame::Move physMove = root_->moves[i];
        if (rootSym >= 0) {
            int px, py;
            Zobrist::instance().applyInverseSym(rootSym, physMove.x, physMove.y, px, py);
            physMove = PenteGame::Move(px, py);
        }

        std::cout << std::setw(6)  << moveLabel(physMove.x, physMove.y)
                  << std::setw(10) << visits
                  << std::setw(10) << std::setprecision(3) << root_->priors[i]
                  << std::setw(10) << std::setprecision(3) << avgVal
                  << std::setw(10) << std::setprecision(3) << puct
                  << std::setw(10) << status
                  << "\n";
    }
    std::cout << std::string(56, '=') << "\n";
}

namespace {
const char *solvedStatusName(ParallelMCTS::SolvedStatus status) {
    switch (status) {
        case ParallelMCTS::SolvedStatus::SOLVED_WIN:  return "SOLVED_WIN";
        case ParallelMCTS::SolvedStatus::SOLVED_LOSS: return "SOLVED_LOSS";
        case ParallelMCTS::SolvedStatus::SOLVED_DRAW: return "SOLVED_DRAW";
        default:                                       return "UNSOLVED";
    }
}

// Move label: skip 'I' to match board notation (mirrors printBestMoves's moveLabel lambda).
std::string moveLabel(int x, int y) {
    char col = static_cast<char>('A' + x);
    if (col >= 'I') col++;
    return std::string(1, col) + std::to_string(y + 1);
}
} // namespace

std::vector<ParallelMCTS::TopMove> ParallelMCTS::getTopMoves(int topN) const {
    std::vector<TopMove> topMoves;
    if (!root_ || root_->childCapacity == 0)
        return topMoves;

    // HeuristicEvaluator::evaluatePolicy (see PenteGame::evaluateMove) gives
    // every ordinary, non-tactical candidate move the same flat baseline
    // score before adding any bonus for an actual pattern (open three,
    // capture, block, fork, five-threat, etc.); with no bonus applied, that
    // baseline normalizes to the exact same prior for every such move at
    // this position. So "prior > 0" alone doesn't mean "tactically
    // relevant" - nearly every legal move clears that bar. The most common
    // nonzero prior at this position *is* that shared baseline (found by
    // frequency rather than hardcoding its raw value, since normalization
    // moves it around); a move only counts as heuristically elevated when
    // its prior is actually above that.
    float baselinePrior = 0.0f;
    {
        std::unordered_map<int64_t, int> counts;
        int bestCount = 0;
        for (int i = 0; i < root_->childCapacity; ++i) {
            float p = root_->priors[i];
            if (p <= 0.0f) continue;
            int64_t key = std::lround(p * 1e6f);
            int count = ++counts[key];
            if (count > bestCount) {
                bestCount = count;
                baselinePrior = p;
            }
        }
    }
    auto isElevated = [&](int i) { return root_->priors[i] > baselinePrior * 1.0001f; };

    struct Entry {
        int index;
        int32_t visits;
        double avgValue;
        SolvedStatus status;
    };
    std::vector<Entry> entries;
    entries.reserve(root_->childCapacity);
    for (int i = 0; i < root_->childCapacity; ++i) {
        const ThreadSafeNode *child = root_->children[i];
        // An elevated-prior move belongs in the report even if MCTS hasn't
        // visited it yet - so this doesn't skip one just because it has no
        // node.
        if (!child && !isElevated(i)) continue;
        int32_t visits = child ? child->visits.load(std::memory_order_relaxed) : 0;
        double avgValue = (child && visits > 0) ? child->totalValue.load(std::memory_order_relaxed) / visits : 0.0;
        entries.push_back({i, visits, avgValue,
                           child ? child->solvedStatus.load(std::memory_order_relaxed) : SolvedStatus::UNSOLVED});
    }
    std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) {
        auto rank = [](SolvedStatus s) {
            return s == SolvedStatus::SOLVED_WIN  ? 0 :
                   s == SolvedStatus::UNSOLVED     ? 1 : 2;
        };
        int ra = rank(a.status), rb = rank(b.status);
        if (ra != rb) return ra < rb;
        // A root-visit floor (-v, see api/engine.py's run_search) can leave
        // many candidates tied at the exact same visit count - without this,
        // std::sort has nothing left to order them by and its result among
        // ties isn't guaranteed to track move quality at all (not a stable
        // sort, and the ties came in original child-index order to begin
        // with, not strength order). avgValue is the next-best signal MCTS
        // actually has for an otherwise-tied move - the same term PUCT's own
        // exploitation half already ranks by.
        if (a.visits != b.visits) return a.visits > b.visits;
        return a.avgValue > b.avgValue;
    });

    double sqrtRootVisits = std::sqrt(static_cast<double>(root_->visits.load(std::memory_order_relaxed)));
    double c = config_.explorationConstant;

    // Precompute physical-coord translation for canonical root moves.
    int rootSym = -1;
    if (root_->canonicalSym >= 0) {
        initialGame_.getCanonicalHash(rootSym);
    }

    // Report the top `topN` by strength (status, then visits - as before),
    // plus any heuristically-elevated move that fell outside that cutoff:
    // topN or "all elevated moves", whichever is more.
    std::vector<int> shown;
    shown.reserve(entries.size());
    for (int k = 0; k < static_cast<int>(entries.size()) && k < topN; ++k)
        shown.push_back(entries[k].index);
    for (const Entry &e : entries) {
        if (isElevated(e.index) && std::find(shown.begin(), shown.end(), e.index) == shown.end())
            shown.push_back(e.index);
    }

    for (int i : shown) {
        const ThreadSafeNode *child = root_->children[i];
        int32_t visits = child ? child->visits.load(std::memory_order_relaxed) : 0;
        double avgVal = visits > 0 ? child->totalValue.load(std::memory_order_relaxed) / visits : 0.0;
        SolvedStatus status = child ? child->solvedStatus.load(std::memory_order_relaxed) : SolvedStatus::UNSOLVED;
        double puct = status == SolvedStatus::SOLVED_WIN  ?  std::numeric_limits<double>::infinity() :
                      (status == SolvedStatus::SOLVED_LOSS || status == SolvedStatus::SOLVED_DRAW)
                          ? -std::numeric_limits<double>::infinity() :
                      avgVal + c * root_->priors[i] * sqrtRootVisits / (1.0 + visits);

        PenteGame::Move physMove = root_->moves[i];
        if (rootSym >= 0) {
            int px, py;
            Zobrist::instance().applyInverseSym(rootSym, physMove.x, physMove.y, px, py);
            physMove = PenteGame::Move(px, py);
        }

        TopMove top;
        top.move = physMove;
        top.visits = visits;
        top.avgValue = avgVal;
        top.puct = puct;
        top.solvedStatus = status;
        top.prior = root_->priors[i];
        topMoves.push_back(top);
    }
    return topMoves;
}

std::string ParallelMCTS::toJSON(double wallTime, int topN) const {
    int iters = totalIterations.load();
    int totalVisits = getTotalVisits();

    std::ostringstream out;
    out << std::fixed << std::setprecision(4);
    out << "{";
    out << "\"simulations\":" << iters << ",";
    out << "\"wallTimeSec\":" << wallTime << ",";
    out << "\"treeSize\":" << getTreeSize() << ",";
    out << "\"totalVisits\":" << totalVisits << ",";
    if (arena_) {
        out << "\"arenaUsedMB\":" << (arena_->bytesUsed() / (1024.0 * 1024.0)) << ",";
        out << "\"arenaTotalMB\":" << (arena_->totalSize() / (1024.0 * 1024.0)) << ",";
        out << "\"arenaUtilizationPct\":" << (100.0 * arena_->bytesUsed() / arena_->totalSize()) << ",";
    }
    out << "\"arenaExhausted\":" << (arenaExhausted_.load(std::memory_order_relaxed) ? "true" : "false") << ",";
    out << "\"timedOut\":" << (timedOut_.load(std::memory_order_relaxed) ? "true" : "false") << ",";
    SolvedStatus rootStatus = root_ ? root_->solvedStatus.load(std::memory_order_relaxed) : SolvedStatus::UNSOLVED;
    out << "\"solvedStatus\":\"" << (root_ ? solvedStatusName(rootStatus) : "N/A") << "\",";
    double rootVisits = root_ ? root_->visits.load(std::memory_order_relaxed) : 0;
    double rootAvgValue = root_ && rootVisits > 0 ? root_->totalValue.load(std::memory_order_relaxed) / rootVisits : 0.0;
    out << "\"rootAvgValue\":" << rootAvgValue << ",";

    if (root_ && root_->childCapacity > 0) {
        PenteGame::Move best = getBestMove();
        out << "\"bestMove\":\"" << moveLabel(best.x, best.y) << "\",";
    } else {
        out << "\"bestMove\":null,";
    }

    out << "\"topMoves\":[";
    std::vector<TopMove> topMoves = getTopMoves(topN);
    for (size_t i = 0; i < topMoves.size(); i++) {
        const TopMove &m = topMoves[i];
        out << (i == 0 ? "" : ",") << "{";
        out << "\"move\":\"" << moveLabel(m.move.x, m.move.y) << "\",";
        out << "\"visits\":" << m.visits << ",";
        out << "\"prior\":" << m.prior << ",";
        out << "\"avgValue\":" << m.avgValue << ",";
        if (m.solvedStatus == SolvedStatus::UNSOLVED)
            out << "\"puct\":" << m.puct << ",";
        else
            out << "\"puct\":null,";
        out << "\"status\":\"" << solvedStatusName(m.solvedStatus) << "\"";
        out << "}";
    }
    out << "]";
    out << "}";
    return out.str();
}

void ParallelMCTS::setConfig(const Config &config) {
    config_ = config;
}

const ParallelMCTS::Config &ParallelMCTS::getConfig() const {
    return config_;
}

// ============================================================================
// Private Methods
// ============================================================================

ParallelMCTS::ThreadSafeNode *ParallelMCTS::select(ThreadSafeNode *node, PenteGame &game, std::vector<ThreadSafeNode *> &searchPath) {
    // Traverse tree using PUCT selection until we find a leaf node
    while (node->expanded.load(std::memory_order_acquire) && !node->isTerminal()) {
        // Select best child index using PUCT
        int bestIndex = selectBestMoveIndex(node, game);
        if (bestIndex < 0) {
            // childCapacity==0: genuine terminal, already marked. Otherwise every child
            // is SOLVED_LOSS or SOLVED_DRAW (both score -inf, so none could win the
            // argmax) — this node is a proven win (all losses) or draw (at least one
            // draw), but backprop hasn't marked it yet (backprop only runs in Phase 2
            // after an eval round-trip). Mark it now so the worker's solved fast-path
            // can backprop it and unblock the pipeline.
            if (node->childCapacity > 0) {
                bool anyDraw = false;
                for (int i = 0; i < node->childCapacity; ++i) {
                    ThreadSafeNode *sib = node->children[i].load(std::memory_order_acquire);
                    if (sib && sib->solvedStatus.load(std::memory_order_acquire) == SolvedStatus::SOLVED_DRAW) {
                        anyDraw = true;
                        break;
                    }
                }
                SolvedStatus target = anyDraw ? SolvedStatus::SOLVED_DRAW : SolvedStatus::SOLVED_WIN;
                SolvedStatus exp = SolvedStatus::UNSOLVED;
                node->solvedStatus.compare_exchange_strong(
                    exp, target,
                    std::memory_order_release, std::memory_order_relaxed);
            }
            return node;
        }

        assert(bestIndex < node->childCapacity && "bestIndex out of range");
        assert(node->moves != nullptr && "moves array must be allocated before selection");

        // node->moves[] is in canonical coords when node->canonicalSym >= 0 -- always
        // recompute the current symmetry fresh from the live game state rather than
        // trusting node->canonicalSym for the transform itself: this node may have
        // been reached via transposition sharing from a different physical
        // orientation than the one that originally expanded it.
        PenteGame::Move canonMove = node->moves[bestIndex];
        PenteGame::Move physMove = canonMove;
        if (node->canonicalSym >= 0) {
            int currentSym = -1;
            game.getCanonicalHash(currentSym);
            int px, py;
            Zobrist::instance().applyInverseSym(currentSym, canonMove.x, canonMove.y, px, py);
            physMove = PenteGame::Move(px, py);
        }
        game.makeMove(physMove.x, physMove.y);

        // Double-checked locking: fast path avoids lock when child already exists.
        // acquire/release on the atomic pointer ensures a reader that observes the
        // non-null child here also sees all of the child's constructor writes.
        ThreadSafeNode *child = node->children[bestIndex].load(std::memory_order_acquire);
        if (child == nullptr) {
            bool useCanonical = (config_.canonicalHashDepth > 0 &&
                                  game.getMoveCount() <= config_.canonicalHashDepth);
            if (useCanonical) {
                // Shared across every parent/orientation that transposes to this
                // position -- looked up centrally instead of under node's own lock,
                // so no further locking needed here: findOrCreateTranspositionChild
                // guarantees a single winning node per hash, and every racing caller
                // publishing that same pointer into node->children[bestIndex] below
                // is a benign identical-value store.
                int childSym = -1;
                uint64_t hash = game.getCanonicalHash(childSym);
                child = findOrCreateTranspositionChild(hash, canonMove, game.getCurrentPlayer());
                if (!child) return node;  // arena full, treat as leaf
                node->children[bestIndex].store(child, std::memory_order_release);
            } else {
                std::lock_guard<std::mutex> lock(node->nodeSubtreeLock);
                child = node->children[bestIndex].load(std::memory_order_relaxed);  // re-read under lock
                if (child == nullptr) {
                    child = allocateNode();
                    if (!child) return node;  // arena full, treat as leaf
                    child->move = physMove;
                    child->player = game.getCurrentPlayer();
                    child->positionHash = game.getHash();
                    node->children[bestIndex].store(child, std::memory_order_release);
                }
            }
        }

        virtualLossManager_->addVirtualLoss(child);
        node = child;
        searchPath.push_back(node);
    }

    return node;
}

void ParallelMCTS::expand(ThreadSafeNode *node, const PenteGame &game, float value,
                          const std::vector<std::pair<PenteGame::Move, float>> &policy) {
    if (node->expanded.load(std::memory_order_acquire)) return;

    std::lock_guard<std::mutex> lock(node->nodeSubtreeLock);
    if (node->expanded.load(std::memory_order_relaxed)) return;  // double-check

    int capacity = static_cast<int>(policy.size());

    initNodeChildren(node, capacity);
    // initNodeChildren may zero childCapacity if the arena was exhausted;
    // use the actual post-allocation capacity for all subsequent work.
    int actualCap = static_cast<int>(node->childCapacity);
    if (actualCap > 0) {
        node->moves  = static_cast<PenteGame::Move *>(
            allocateFromSlab(sizeof(PenteGame::Move) * actualCap, alignof(PenteGame::Move)));
        node->priors = static_cast<float *>(
            allocateFromSlab(sizeof(float) * actualCap, alignof(float)));

        if (node->moves && node->priors) {
            for (int i = 0; i < actualCap; ++i) {
                node->moves[i]  = policy[i].first;
                node->priors[i] = policy[i].second;
            }

            // Store this node's own move list in canonical (symmetry-folded)
            // coordinates so transposition-shared parents reached from different
            // physical orientations can all use it -- select() re-derives the
            // physical mapping fresh on every visit (never trusts canonicalSym
            // for the transform itself, only as an "is this canonical" flag).
            bool useCanonical = (config_.canonicalHashDepth > 0 &&
                                  game.getMoveCount() <= config_.canonicalHashDepth);
            if (useCanonical) {
                int canonSym = -1;
                game.getCanonicalHash(canonSym);
                const auto &zob = Zobrist::instance();
                for (int i = 0; i < actualCap; ++i) {
                    int cx, cy;
                    zob.applySymToMove(canonSym, node->moves[i].x, node->moves[i].y, cx, cy);
                    node->moves[i] = PenteGame::Move(cx, cy);
                }
                node->canonicalSym = static_cast<int8_t>(canonSym);
            }
        } else {
            // moves/priors allocation failed — collapse to unexpandable leaf
            node->children     = nullptr;
            node->childCapacity = 0;
            actualCap = 0;
        }
    }

    node->childCount = static_cast<uint16_t>(actualCap);
    if (game.isGameOver()) {
        // After a winning move, currentPlayer has already toggled to the NEXT player.
        // The winner is always the previous mover (opponent of currentPlayer).
        // Convention: SOLVED_WIN means the last mover won (a win from the parent's perspective).
        node->value = 1.0f;
        node->solvedStatus.store(SolvedStatus::SOLVED_WIN, std::memory_order_release);
    } else if (capacity == 0) {
        // Not a win, and the evaluator's policy (one entry per legal move) came back
        // empty: board full, no legal moves left, no winner -- a proven draw. Key off
        // `capacity` (the pre-arena requested size) rather than `actualCap`, which can
        // also be 0 when capacity>0 but arena exhaustion collapsed the allocation --
        // that's a different case and must not be marked as a draw.
        node->value = 0.0f;
        node->solvedStatus.store(SolvedStatus::SOLVED_DRAW, std::memory_order_release);
    } else {
        // Record this node's own value estimate (previous-mover-perspective, matching
        // evaluateValue's convention) so selectBestMoveIndex can use it as first-play
        // urgency for this node's still-unvisited children.
        node->value = value;
    }
    node->evaluated.store(true, std::memory_order_relaxed);
    node->expanded.store(true, std::memory_order_release);
}

void ParallelMCTS::backpropagate(ThreadSafeNode *node, float value,
                                 std::vector<ThreadSafeNode *> &searchPath) {
    float currentValue = value;

    // A proven-draw leaf's backpropagated value is always neutral, regardless of
    // what static evaluation (or stale WIN/LOSS guess) the caller computed before
    // expand() marked it solved -- the evaluator has no notion of "proven draw".
    // Checking here (rather than at each call site) covers every path uniformly:
    // first resolution, later re-selection of an already-solved leaf, and the
    // queue-mode Phase 2 round trip all call backpropagate() right after the node's
    // solvedStatus is settled.
    if (node->solvedStatus.load(std::memory_order_relaxed) == SolvedStatus::SOLVED_DRAW) {
        currentValue = 0.0f;
    }

    while (!searchPath.empty()) {
        ThreadSafeNode *current = searchPath.back();
        searchPath.pop_back();

        current->visits.fetch_add(1, std::memory_order_relaxed);

        // Atomic double add for totalValue (fetch_add not available for double pre-C++20)
        double expected = current->totalValue.load(std::memory_order_relaxed);
        while (!current->totalValue.compare_exchange_weak(
                   expected, expected + currentValue, std::memory_order_relaxed));

        // Remove virtual loss if one was applied (root has none)
        if (current->virtualLosses.load(std::memory_order_relaxed) > 0)
            virtualLossManager_->removeVirtualLoss(current);

        // Minimax solved-status propagation
        if (!searchPath.empty()) {
            ThreadSafeNode *parent = searchPath.back();
            auto status = current->solvedStatus.load(std::memory_order_acquire);
            if (status == SolvedStatus::SOLVED_WIN) {
                // Current player at parent has a winning move → parent's mover loses.
                SolvedStatus exp = SolvedStatus::UNSOLVED;
                parent->solvedStatus.compare_exchange_strong(
                    exp, SolvedStatus::SOLVED_LOSS,
                    std::memory_order_release, std::memory_order_relaxed);
            } else if (status == SolvedStatus::SOLVED_LOSS || status == SolvedStatus::SOLVED_DRAW) {
                // This child is a proven loss-or-draw for the mover. Check if every one
                // of parent's children is now resolved (a WIN child would already have
                // short-circuited parent to SOLVED_LOSS above, so none of them can be a
                // WIN here) — if so, parent is a proven win unless at least one child
                // only managed a draw, in which case parent is a proven draw.
                // Scan under nodeSubtreeLock to avoid races with lazy child creation.
                // This rescan is idempotent: re-running it for an already-resolved parent
                // (e.g. from a re-selected already-solved child) is a harmless no-op, since
                // the compare_exchange below only takes effect starting from UNSOLVED.
                if (parent->solvedStatus.load(std::memory_order_relaxed) == SolvedStatus::UNSOLVED) {
                    bool allResolved = true;
                    bool anyDraw = false;
                    {
                        std::lock_guard<std::mutex> lock(parent->nodeSubtreeLock);
                        for (int i = 0; i < parent->childCapacity; ++i) {
                            ThreadSafeNode *sib = parent->children[i].load(std::memory_order_acquire);
                            if (sib == nullptr) {
                                allResolved = false;
                                break;
                            }
                            auto sibStatus = sib->solvedStatus.load(std::memory_order_acquire);
                            if (sibStatus == SolvedStatus::SOLVED_DRAW) {
                                anyDraw = true;
                            } else if (sibStatus != SolvedStatus::SOLVED_LOSS) {
                                allResolved = false;
                                break;
                            }
                        }
                    }
                    if (allResolved && parent->childCapacity > 0) {
                        SolvedStatus target = anyDraw ? SolvedStatus::SOLVED_DRAW : SolvedStatus::SOLVED_WIN;
                        SolvedStatus exp = SolvedStatus::UNSOLVED;
                        parent->solvedStatus.compare_exchange_strong(
                            exp, target,
                            std::memory_order_release, std::memory_order_relaxed);
                    }
                }
            }
        }

        currentValue = -currentValue;  // flip for parent's perspective
    }
}

int ParallelMCTS::selectBestMoveIndex(ThreadSafeNode *node, const PenteGame &game) const {
    // Simplified PUCT selection - assumes priors are already set
    int cap = node->childCapacity;
    double explorationFactor = config_.explorationConstant;
    int32_t parentVisits = node->visits.load(std::memory_order_relaxed);
    double sqrtParentVisits = std::sqrt(static_cast<double>(parentVisits));

    // First-play urgency: an unvisited child has no Q estimate yet. A flat 0.0
    // default is only reasonable when real Q-values cluster near 0; in a position
    // that's bad for the mover (every real child Q strongly negative, e.g. "block
    // this threat or lose"), 0.0 looks artificially better than the correctly-
    // discovered best move once that move's exploration bonus decays from repeated
    // visits — so search keeps chasing brand-new losing moves instead of committing
    // to the best one, and the effect worsens as parentVisits grows. Seed with the
    // parent's own value estimate instead (negated: node->value is in the previous-
    // mover's perspective, i.e. the opponent of node's own mover).
    double fpu = -static_cast<double>(node->value);

    // Root visit floor (Config::minRootVisits): while any not-yet-solved root
    // move still sits below the floor, force selection to the least-visited such
    // move instead of scoring by PUCT. Only applies at the root -- deeper nodes
    // are reached unevenly by design and keep standard, unconstrained PUCT.
    // Concurrent workers naturally spread across under-floor children because
    // addVirtualLoss() (called right after select() returns) raises this child's
    // effective-visits count for the next thread's call, same as ordinary PUCT
    // relies on to avoid every worker piling onto one path.
    if (node == root_ && config_.minRootVisits > 0) {
        int floorIndex = -1;
        int32_t floorVisits = std::numeric_limits<int32_t>::max();
        for (int i = 0; i < cap; ++i) {
            ThreadSafeNode *child = node->children[i].load(std::memory_order_acquire);
            if (child && child->solvedStatus.load(std::memory_order_acquire) != SolvedStatus::UNSOLVED)
                continue;  // proven subtree: more visits wouldn't add information
            int32_t effectiveVisits = child ? virtualLossManager_->getEffectiveVisits(child) : 0;
            if (effectiveVisits < config_.minRootVisits && effectiveVisits < floorVisits) {
                floorVisits = effectiveVisits;
                floorIndex = i;
            }
        }
        if (floorIndex >= 0) return floorIndex;
    }

    int bestIndex = -1;
    double bestValue = -std::numeric_limits<double>::infinity();

    // Score all children (visited and unvisited) in one pass.
    // Unvisited (null) children contribute exploitation=fpu so their exploration
    // term drives selection until they are visited — correct AlphaZero PUCT.
    for (int i = 0; i < cap; ++i) {
        ThreadSafeNode *child = node->children[i].load(std::memory_order_acquire);

        int32_t effectiveVisits;
        double  exploitation;
        if (child == nullptr) {
            effectiveVisits = 0;
            exploitation    = fpu;
        } else {
            effectiveVisits = virtualLossManager_->getEffectiveVisits(child);
            auto childStatus = child->solvedStatus.load(std::memory_order_acquire);
            if (childStatus == SolvedStatus::SOLVED_WIN) {
                exploitation = std::numeric_limits<double>::infinity();
            } else if (childStatus == SolvedStatus::SOLVED_LOSS || childStatus == SolvedStatus::SOLVED_DRAW) {
                // A proven draw is better than a proven loss, but from the selection
                // standpoint both are "fully known, stop spending visits here" — send
                // search budget to still-unresolved siblings instead.
                exploitation = -std::numeric_limits<double>::infinity();
            } else {
                exploitation = (effectiveVisits == 0) ? fpu :
                    static_cast<double>(child->totalValue.load(std::memory_order_relaxed)) / effectiveVisits;
            }
        }

        double exploration = explorationFactor * node->priors[i] * sqrtParentVisits / (1.0 + effectiveVisits);
        double score       = exploitation + exploration;

        if (score > bestValue) {
            bestValue = score;
            bestIndex = i;
        }
    }

    return bestIndex;
}

ParallelMCTS::ThreadSafeNode *ParallelMCTS::findOrCreateTranspositionChild(uint64_t hash, const PenteGame::Move &move,
                                                                            PenteGame::Player player) {
    TranspositionShard &shard = transpositionShards_[hash & (kTranspositionShards - 1)];
    std::lock_guard<std::mutex> lock(shard.mutex);

    auto it = shard.map.find(hash);
    if (it != shard.map.end()) return it->second;

    ThreadSafeNode *node = allocateNode();
    if (!node) return nullptr;  // arena exhausted
    node->move = move;
    node->player = player;
    node->positionHash = hash;
    shard.map.emplace(hash, node);
    return node;
}

ParallelMCTS::ThreadSafeNode *ParallelMCTS::allocateNode() {
    void *mem = allocateFromSlab(sizeof(ThreadSafeNode), alignof(ThreadSafeNode));
    if (!mem) {
        arenaExhausted_.store(true, std::memory_order_relaxed);
        return nullptr;
    }
    auto *node = new (mem) ThreadSafeNode();
    nodeCount.fetch_add(1, std::memory_order_relaxed);
    return node;
}

void ParallelMCTS::initNodeChildren(ThreadSafeNode *node, int capacity) {
    if (capacity <= 0) {
        node->children = nullptr;
        node->childCapacity = 0;
        return;
    }

    using AtomicChild = std::atomic<ThreadSafeNode *>;
    auto *children = static_cast<AtomicChild *>(
        allocateFromSlab(sizeof(AtomicChild) * capacity, alignof(AtomicChild)));
    if (!children) {
        node->children = nullptr;
        node->childCapacity = 0;
        return;
    }
    // Arena memory is raw bytes — placement-construct each atomic rather than
    // memset, so the objects are properly initialized (not just zero bytes).
    for (int i = 0; i < capacity; ++i) new (&children[i]) AtomicChild(nullptr);
    node->children    = children;
    node->childCapacity = static_cast<uint16_t>(capacity);
    node->childCount  = 0;
}
