# DECOMPOSITION — the task in named parts, before any code

**Task:** given the shop, get an ordering policy by three routes (order-up-to sweep, value iteration,
Q-learning), score all three by one rule, change one condition of the shop (a delivery fee), and recommend
one route in writing.

I wrote this before opening the notebook, from the README only.

## 1. The subproblems

| # | Subproblem | What it does |
|---|---|---|
| S1 | **Shop definition** | Fixes the shop: capacity, prices, demand distribution, start stock, γ, delivery fee K. Everything else reads from it. |
| S2 | **Scoring rule** | Takes any policy and returns one number: its exact expected discounted return from start stock 5 in the endless shop. Also turns a score into regret (optimum − score). |
| S3 | **Route A: order-up-to sweep** | Simulates every level S = 0..10 for some episodes, keeps the level with the best mean simulated return. Uses only a simulator. |
| S4 | **Route B: value iteration** | Builds Q(s,a) = R + γ·Σ P·V from the model (P, R), repeats V ← max_a Q until V stops moving, returns the greedy policy. Uses only the model. |
| S5 | **Route C: Q-learning** | Lives in the shop day by day: ε-greedy choice + one sampled update of Q(s,a). Returns the greedy policy. Uses only experience. |
| S6 | **Experiment runner** | Runs S3–S5 on the same shop, γ and the same 10 seeds; records score, regret, days used, backups, time, spread across seeds. Runs it for K = 0, for my chosen K > 0, and for equal day budgets. |
| S7 | **Write-up / decision** | Reads the numbers from S6 (results.json) and argues which route to recommend, for which manager, what would reverse it, what is not settled. |

**Completeness check.** The task sentence has five verbs: *obtain* (S3, S4, S5), *score* (S2), *change one
condition* (S1 + S6), *compare* (S6), *recommend* (S7). S1 is needed by all of them. Every verb maps to at
least one subproblem, so nothing is missing.

**No overlap.** Each route only produces a policy; none of them scores itself — scoring is only in S2. So a
route cannot "grade its own homework". The runner (S6) does not compute anything about policies, it only
calls the others and collects numbers.

**Could it be smaller?** I could merge S2 into S6, but I kept the scoring rule separate because it must be
*identical* for all three routes, and writing it once is the easiest way to guarantee that. I kept the three
routes apart because they need different inputs (simulator / model / experience), which is the whole point of
the comparison.

## 2. Inputs, outputs and data flow

| Subproblem | Input | Output |
|---|---|---|
| S1 Shop | numbers: capacity=10, price, costs, `demand_probs` (7 floats summing to 1), start_stock=5, γ=0.95, K ≥ 0 | `ShopParams`; from it `P` shape (11, 11, 11) = (actions, states, next states), `R` shape (11, 11), `mask` bool (11, 11) of legal orders |
| S2 Scoring | `ShopParams`, policy table (11×11, rows sum to 1, zero on illegal orders), γ < 1 | `score: float` (tenge); regret = optimum − score |
| S3 Sweep | `ShopParams`, γ, `n_episodes: int`, `seed: int` | policy (order-up-to S\*), chosen S\*, days used = 11 × n_episodes × 100 |
| S4 Value iteration | `P`, `R`, `mask`, γ, tolerance | `V` (11,), `Q` (11, 11), greedy policy, number of sweeps / backups; 0 days |
| S5 Q-learning | simulator `env` (step returns s', r), γ, `n_steps`, `seed`, α, half-life, ε, `mask` | `Q` (11, 11), greedy policy; days used = n_steps |
| S6 Runner | S1 for each K, seeds 0..9, budgets of days | table per route: mean/sd/min/max score and regret, days, backups, sec/run → `results.json` |
| S7 Write-up | `results.json`, printed notebook tables | `JUSTIFICATION.md` |

**Data flow (in order):**

1. S1 → `ShopParams`, `P`, `R`, `mask`.
2. S1 → S4 (gets `P`, `R`) → policy\_VI → S2 → **optimum** (score of VI).
3. S1 → S3 (gets only a simulator) → policy\_sweep → S2 → score → regret vs optimum.
4. S1 → S5 (gets only a simulator) → policy\_Q → S2 → score → regret vs optimum.
5. Steps 3–4 repeated for seeds 0..9 by S6; steps 2–4 repeated for K = 0 and K > 0, and for equal budgets.
6. S6 → `results.json` → S7.

```
S1 ──P,R──> S4 ──policy──┐
S1 ──sim──> S3 ──policy──┼──> S2 (score) ──> S6 (tables, results.json) ──> S7
S1 ──sim──> S5 ──policy──┘
```

**Failure handling (so each part can be built alone):**

- S4: if V is still moving after a max number of sweeps → stop with an error, do not return a policy. If Q has
  NaN/inf on a legal order → error.
- S5: Q starts at −∞ on illegal orders, so the greedy policy can never pick an illegal order. If the budget is
  very small, the policy may be bad — that is a result, not an error.
- S3: with too few episodes, two close levels may be swapped — again recorded as a result.
- S2: refuses policies whose rows are not distributions or put weight on orders that don't fit; needs γ < 1.

## 3. Constraints, assumptions and the reason for the split

**Constraints**

- Same shop, same γ = 0.95, same scoring rule (S2), same 10 seeds for every route (S6).
- S4 may use `P` and `R`; S3 and S5 may **not** — they only see simulated days.
- Orders must fit on the shelf (0..10 − stock) in every route.
- Only one condition is changed in Part 4: the delivery fee K.
- Every number in S7 must come from S6's printed output.

**Assumptions**

- Lead time is zero and unmet demand is lost (matters for S1/S4: otherwise stock alone is not a Markov state and
  the table `P` would be wrong).
- Demand is i.i.d. and stationary (matters most for S4 and S5: both assume the same `P` every day).
- The shop has no end; the 100-day cut is truncation, so Q-learning still bootstraps on the last day (S5).
- The simulator is the true shop (S3 and S5: in a real shop days are expensive, which I discuss in S7).
- The default α = 0.5 with decay, ε = 0.2 are reasonable for S5 (I do not tune them).

**Why this split.** It follows *what each route is allowed to know*: model vs simulator vs experience. That makes
the comparison fair, because the only thing that differs between S3, S4, S5 is the route, and the scoring is
written once.

**Alternative split I rejected:** split by *stage* — "learning" (VI + Q-learning together, since both compute Q
tables) vs "evaluation" (sweep + scoring together, since the sweep is basically an evaluation loop). I rejected
it because it mixes a route with the scoring rule: the sweep would be graded by the same code that picks it, and
VI and Q-learning would look like one thing although they need completely different inputs (model vs days).

**Riskiest assumption:** that the demand distribution is known and stationary. If it is wrong, value iteration's
"exact optimum" is the optimum of the wrong shop, and the whole regret scale (which is measured against VI) moves.
