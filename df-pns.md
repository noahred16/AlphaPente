# df-pn implementation reference: Pente endgame solver

## 0. Design summary

- df-pn over a DAG held entirely in RAM.
- The **node store is the DAG**. There is no separate transposition table.
- Nodes are found by position hash. Edges are implicit: generate moves, then look up each child.
- No child or parent pointers, and no backpropagation worklist.
- Fixed memory budget; low-value nodes are overwritten when space runs out.
- One solve at a time. Clear the store between solves.

## 1. Proof-number search (PNS) background

Goal: decide whether the attacker (side to move at the root) can force a win. A draw counts as a disproof.

- **OR node:** attacker to move. One proven child proves it.
- **AND node:** defender to move. All children must be proven.
- `pn(n)`: minimum number of frontier leaves that must be proven to prove `n`.
- `dn(n)`: minimum number of frontier leaves that must be disproven to disprove `n`.

| Node | pn | dn |
|---|---|---|
| Unexpanded, unknown | 1 | 1 |
| Proven | 0 | INF |
| Disproven | INF | 0 |
| OR | min over children `pn` | sum over children `dn` |
| AND | sum over children `pn` | min over children `dn` |

Classic PNS repeatedly expands the **most-proving node** (smallest `pn` child at OR, smallest `dn` child at AND) and updates its ancestors. df-pn follows the same order on trees (up to ties), but searches depth-first and stays in a subtree until a threshold is reached.

## 2. phi/delta formulation

| | OR node | AND node |
|---|---|---|
| `phi` | pn | dn |
| `delta` | dn | pn |

    phi(n)   = min over children c of delta(c)
    delta(n) = sum over children c of phi(c)

## 3. Pente specifics

Confirm these against the variant you are solving.

- A placement wins by making five or more in a row, or by reaching five captured pairs.
- A capture flanks exactly two adjacent opponent stones. One move can capture in several directions.
- Moving between two opponent stones does not get your pair captured.

### No cycles
Every move places one stone, so `stones on board + stones captured` rises by one each ply. A full game state therefore never repeats, and no repetition or GHI handling is needed. The state must include both capture counts.

### Position key (Zobrist)
Include:
- each (square, color) stone
- side to move
- each player's capture count
- any other variant state that affects legality or the result

Update incrementally, including XORing out captured stones and old capture counts. Use a fixed seed so checkpoints reload.

### Terminal values
Values are relative to the side to move at the node.

| Situation | (phi, delta) |
|---|---|
| Previous move won the game | (INF, 0) |
| Draw (no legal move), OR node | (INF, 0) |
| Draw (no legal move), AND node | (0, INF) |

Check for a win **before** checking for a full board.

## 4. Node store

    struct Node {          // 24 bytes with 8-byte alignment
        u64 key;
        u32 phi;
        u32 delta;
        u32 work;          // 0 = empty slot
        u32 reserved;
    }

    store = array of buckets, 4 nodes per bucket
    bucket index = key & (num_buckets - 1)     // power of two

Example: 2^23 buckets = about 33.5 million nodes in 768 MiB.

### lookup(key)
Return the node in the bucket with a matching full key, else "missing". Unknown children start at `(1, 1)`.

### save(key, phi, delta, work)
Write to the first of:
1. the slot with the same key
2. an empty slot
3. the unsolved slot with the least work
4. if all are solved, the slot with the least work

No pinning of the search path is needed, because each active frame keeps its own child values (section 5).

A 64-bit key collision is unlikely but possible, and could corrupt a result. Verify important proofs (section 7).

## 5. Search

`mid` searches while `phi < th_phi` and `delta < th_delta`, and returns the node's numbers.

    INF = 2^31 - 1

    solve(root):
        clear store
        (phi, delta) = mid(root, INF, INF)
        // phi == 0 -> proven, delta == 0 -> disproven

    mid(n, th_phi, th_delta) -> (phi, delta):
        start = nodes_visited
        nodes_visited += 1

        if n is terminal:
            (phi, delta) = terminal_values(n)
            save(n, phi, delta)
            return (phi, delta)

        moves = generate_moves(n)
        child[i] = (1, 1) for each move          // local copy on the stack

        loop:
            for each i:
                if lookup(child_key(n, moves[i])) hits:
                    child[i] = stored values     // picks up transpositions
                // else keep the local value

            phi   = min(child[i].delta)
            delta = sum_phi(child)

            if phi >= th_phi or delta >= th_delta:
                save(n, phi, delta)              // work as below
                return (phi, delta)

            best   = index with smallest child[i].delta   // ties: move order
            delta2 = smallest delta among the others, or INF

            c_th_phi = INF if th_delta == INF
                       else th_delta - (delta - child[best].phi)

            c_th_delta = min(th_phi, grow(delta2))

            make(moves[best])
            child[best] = mid(n, c_th_phi, c_th_delta)
            unmake(moves[best])

    sum_phi(child):
        if any child[i].phi == INF: return INF
        return min(sum of child[i].phi, INF - 1)     // use u64 for the sum

    grow(delta2):                                    // 1+epsilon trick
        if delta2 == INF: return INF
        return min(INF, max(delta2 + 1, ceil(delta2 * (1 + EPS))))

    EPS = 0.25 to start; EPS = 0 gives plain df-pn

`work` saved for a node = its previous stored work (if still present) + `nodes_visited - start`, saturated to u32. It is always at least 1.

### Threshold meaning
- `c_th_phi`: the parent's `delta` budget minus what the siblings use.
- `c_th_delta`: return when the parent's limit is hit or a sibling looks sufficiently better.

Assert before recursing:

    child[best].phi < c_th_phi and child[best].delta < c_th_delta

### Why keep local child values
If a child is overwritten, or never kept, the parent still remembers what it returned. Without this, the loop can pick the same child forever. A very small store can still cause a great deal of re-search.

Recursion depth is bounded by the remaining game length, but each frame holds a move list and child array. Preallocate these per ply.

## 6. DAG behavior

- Transpositions hit the same node automatically.
- Other ancestors of a changed node may be stale until revisited. This is expected.
- **Double counting:** a shared descendant can be summed through several children, inflating `delta`. Results stay valid, but ordering can suffer. Measure first; if it hurts, try weak proof-number search: `max(child phi) + (unsolved children - 1)`, with any `phi == INF` still giving INF.

## 7. Using and verifying a proof

- At a proven OR node, the winning move leads to a child with `delta == 0`.
- At a proven AND node, every reply must lead to a proven child.
- If a needed node was overwritten, search it again from that position.
- To verify, walk the proof with an independent checker: follow the one winning move at OR nodes, try every reply at AND nodes, and confirm each line ends in an attacker win. Memoize by full state, not just the 64-bit key.

## 8. Checkpoints (optional)

Only worthwhile if one solve runs a long time.

- Write a header (format version, rules, root position, attacker, Zobrist seed, bucket count, node size) followed by the node array.
- Write to a temporary file, then rename.
- Save between node updates (lock if multithreaded).
- To resume, reload with the same layout and call `mid(root, INF, INF)`.

## 9. Later improvements

- Detect an immediate win for the side to move and score it `(0, INF)` without expanding.
- Initialize unknown children with a heuristic instead of `(1, 1)`.
- Order threats and captures first.
- Map the 8 board symmetries to one key, if the variant's rules are symmetric for the positions searched.
- Restrict defender replies to threat answers only with a sound argument; captures make this subtle.

## 10. Testing checklist

- [ ] Captures in one and several directions; make/unmake restores key and counts
- [ ] Moving into a flanked pair captures nothing
- [ ] Win by five in a row and by fifth captured pair
- [ ] Draws at OR and AND nodes
- [ ] Single-child node (`delta2 = INF`)
- [ ] Small endgames compared with exhaustive minimax
- [ ] Same answers with a tiny store and a large store
- [ ] Same answers with `EPS = 0` and `EPS = 0.25`
- [ ] Resumed checkpoint matches an uninterrupted run, if implemented
