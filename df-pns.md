# df-pn implementation reference
 
## 1. Proof-number search (PNS) background
 
### Problem
Decide a binary goal on a game tree, e.g. "can the attacker force a win?" Anything that is not a proof (including a draw, if the goal is "win") is a disproof.
 
- **OR node:** attacker to move. One proven child proves it.
- **AND node:** defender to move. All children must be proven.
### Proof and disproof numbers
- `pn(n)`: minimum number of frontier leaves that must be proven to prove `n`.
- `dn(n)`: minimum number of frontier leaves that must be disproven to disprove `n`.
| Node | pn | dn |
|---|---|---|
| Unexpanded, unknown | 1 | 1 |
| Proven | 0 | INF |
| Disproven | INF | 0 |
| OR | min over children `pn` | sum over children `dn` |
| AND | sum over children `pn` | min over children `dn` |
 
### Algorithm
1. From the root, follow the child with minimal `pn` at OR nodes and minimal `dn` at AND nodes.
2. Expand the leaf reached (the **most-proving node**).
3. Update numbers along the path to the root.
4. Stop when the root has `pn == 0` (proven) or `dn == 0` (disproven).
PNS is best-first and needs no evaluation function, but it stores the whole tree.
 
## 2. df-pn idea
 
df-pn searches depth-first. It stays in a subtree until that subtree stops being the best place to work, as judged by two thresholds, and keeps results in a transposition table (TT). On trees it follows the same most-proving-node order as PNS, up to ties.
 
## 3. phi/delta formulation
 
This removes the separate OR and AND code.
 
| | OR node | AND node |
|---|---|---|
| `phi` | pn | dn |
| `delta` | dn | pn |
 
For every internal node:
 
    phi(n)   = min over children c of delta(c)
    delta(n) = sum over children c of phi(c)
 
Terminal values are relative to the node's mover:
 
| Outcome | (phi, delta) |
|---|---|
| Mover achieves its side of the goal | (0, INF) |
| Mover fails | (INF, 0) |
 
The attacker's goal is to prove; the defender's is to disprove. So a draw under a "win" goal is `(INF, 0)` at an OR node and `(0, INF)` at an AND node.
 
## 4. Thresholds
 
Search node `n` while `phi(n) < th_phi` **and** `delta(n) < th_delta`.
 
Let `best` be the child with the smallest `delta`, and `delta2` the second-smallest `delta` (INF if there is only one child). Call `best` with:
 
    child_th_phi   = th_delta(n) - (delta(n) - phi(best))
    child_th_delta = min(th_phi(n), delta2 + 1)
 
- `child_th_phi`: the parent's `delta` budget minus what the siblings already use. The thresholds swap roles because the child's `phi` feeds the parent's `delta`.
- `child_th_delta`: return when the parent's limit is hit, or a sibling becomes strictly better.
## 5. Pseudocode
 
    INF = large constant (e.g. 2^31 - 1)
 
    solve(root):
        mid(root, INF, INF)
        (phi, delta) = lookup(root)
        // root is an OR node:
        //   phi == 0   -> proven
        //   delta == 0 -> disproven
 
    lookup(n):
        return TT[key(n)] if present, else (1, 1)
 
    mid(n, th_phi, th_delta):
        if n is terminal:
            store(n, terminal_values(n))
            return
 
        children = generate_children(n)     // non-empty if n is not terminal
 
        loop:
            phi   = min(lookup(c).delta for c in children)
            delta = sum_phi(children)
 
            if phi >= th_phi or delta >= th_delta:
                store(n, (phi, delta))
                return
 
            best, delta2 = select(children)
 
            if th_delta == INF:
                c_th_phi = INF
            else:
                c_th_phi = th_delta - (delta - lookup(best).phi)
            c_th_delta = min(th_phi, sat_add(delta2, 1))
 
            mid(best, c_th_phi, c_th_delta)
 
    sum_phi(children):
        if any lookup(c).phi == INF: return INF
        return min(sum of lookup(c).phi, INF - 1)
 
    select(children):
        best   = child with smallest lookup(c).delta   // ties: first in move order
        delta2 = smallest delta among the other children, or INF
        return best, delta2
 
    sat_add(a, b):
        return min(a + b, INF)
 
## 6. Implementation notes
 
### Arithmetic
- Use a wider type for intermediate sums, or saturate after each addition.
- Clamp large finite sums to `INF - 1`. Otherwise overflow can look like a solved node.
- Never compute with `th_delta == INF` as if it were an ordinary number.
### Invariant worth asserting
On entry to a child from the loop:
 
    lookup(best).phi   < c_th_phi
    lookup(best).delta < c_th_delta
 
If this fails, check the threshold formulas and the phi/delta swap.
 
### Transposition table
- The key must include everything that affects the result, including side to move.
- The pseudocode assumes `store` always succeeds. Start with an unbounded hash map.
- With a bounded table, evicting entries that the active loop needs can cause endless re-search. Common policies keep entries with large subtree sizes and prefer to retain solved ones.
- Store a verification key to detect index collisions.
### Move generation
- A player with no legal moves is terminal. Score it by your game's rules.
- Order promising moves first, since it decides ties.
## 7. Cycles and transpositions
 
The basic pseudocode is safe for trees and acyclic graphs. It needs extra work if positions can repeat.
 
- **Repetition:** keep a set of positions on the current path. Treat a move back into that set according to the game's repetition rule.
- **Graph history interaction (GHI):** a result that depends on a repetition may be false on another path. Storing it by position alone is unsound. See Kishimoto and Müller's work on GHI.
- **Double counting:** in a DAG, shared descendants are summed more than once, inflating `delta`. Search stays valid on acyclic graphs but can be much slower.
- **Depth limits:** a cutoff result depends on remaining depth, so do not store it as an unconditional disproof.
## 8. Improvements (add after the basic version works)
 
- **1+epsilon trick** (Pawlewicz and Lew), to reduce switching between similar siblings:
      c_th_delta = min(th_phi, max(sat_add(delta2, 1), ceil(delta2 * (1 + eps))))
 
  Handle `delta2 == INF` first. `eps = 0.25` is a reasonable value to try.
- **Heuristic initialization:** return something better than `(1, 1)` for unseen nodes, e.g. based on the number of legal replies. Keep both values at least 1 for unsolved nodes.
- **df-pn+** (Nagai): adds heuristic costs to edges as well as leaf initialization.
## 9. Testing checklist
 
- [ ] One-move proof and one-move disproof at the root
- [ ] Terminal root
- [ ] Node with a single child (`delta2 = INF`)
- [ ] Draws scored correctly at both OR and AND nodes
- [ ] Random small trees compared with exhaustive minimax
- [ ] Transposing positions in an acyclic game
- [ ] Repetition cases, if the game has them
- [ ] Same answers with 1+epsilon enabled and disabled
 

