# JUSTIFICATION — which route, and why

All numbers below are printed by my notebook (`lab07_three_routes.ipynb`) and are in `results.json`.
Common settings: γ = 0.95, seeds 0–9, start stock 5, scoring = exact discounted return in the endless shop.
Q-learning: α = 0.5 decaying as α/(1 + n/50), ε = 0.2 (defaults, not changed). Sweep in Part 3/4b: 30 episodes
of 100 days per level (33,000 days).

## 1. What was held identical

**What I wrote:** `bellman_backup` (value iteration's one-step lookahead, Q = R + γ·P·V, −∞ on orders that do not
fit), `epsilon_greedy` (random legal order with probability ε, otherwise the best legal order) and `q_update`
(Q(s,a) += α·[r + γ·max over legal a' of Q(s',a') − Q(s,a)], always bootstrapping, because the 100-day cut is
truncation, not termination). I also chose the fee K = 200. Everything else (shop, drivers, scoring,
`compare_strategies`) was supplied.

**Checks:** `check_bellman_backup: all three tests passed` and `check_q_learning: all tests passed`. They test
the shapes, the formula on small cases (one built from the shop's own rules), that only legal orders are chosen
and that the update moves the right entry by the right amount. They do **not** test that Q-learning finds a good
policy — only the comparison tables show that.

**Held identical:** the same `ShopParams` per comparison, the same γ = 0.95, the same `score_policy` for every
route, and the same seeds 0–9 for the two random routes (cells of Part 3 and 4b, `compare_strategies(..., seeds=SEEDS)`).

**Not identical:** the information and the days. Value iteration uses the table and 0 days; the sweep used 33,000
simulated days; Q-learning used 100,000 days. That is why Part 4c gives both sample routes the same budget.

## 2. Why each route behaves as it does

**Value iteration — Bellman optimality + contraction.** The backup is a γ-contraction, so repeating it converges
to the unique optimal V\*, and the greedy policy of V\* is optimal. Expected: an exact optimum, no randomness.
Observed: 386 sweeps on the lecture shop, score 8,460.2, and with K = 200 it found an (s, S) rule
"order up to 6 when stock ≤ 2" scoring 6,065.5 — a shape the sweep cannot even represent.
*Where it stops applying:* when P and R are not known (a real shop does not know its demand distribution exactly),
or when the state space is too large for a table (many products, delivery delays → stock-on-the-road in the state).

**Order-up-to sweep — search inside a restricted policy class, by Monte Carlo.** It can only be as good as the
best order-up-to rule. With K = 0 the optimal policy *is* an order-up-to rule (VI's policy is "order up to 4 when
stock ≤ 3", i.e. order-up-to-4), so the sweep found it: regret 0.0 on all 10 seeds. With a fixed delivery fee
classical inventory theory says an (s, S) rule is better (order less often but more at once), so I expected the
sweep to lose — and it lost 983.3 tenge at K = 200, the same on all seeds (sd 0.0), because it picked level 4 every
time. More days cannot fix this: it is a bias of the policy class, not noise. *Where it stops applying:* any shop
where the optimal rule is not of the order-up-to form (fees, delays, seasonal demand).

**Q-learning — stochastic approximation of the Bellman optimality equation from samples.** It needs no model and
can represent any table policy, so it can in principle find the (s, S) rule. But each update is one noisy sample, and
it converges only with enough visits to every (s, a) and a decaying step size. Expected: no bias, but noise that
shrinks with days. Observed with K = 200: mean regret 641.8 after 1,000 days, 204.6 after 10,000, 46.2 after 30,000.
Then 86.2 after 100,000 days (sd 108.2, max 373.9), i.e. not monotone — the greedy policy can still flip between
near-equal orders, so "more days" is not automatically better. *Where it stops applying:* when days are expensive
(each one is a real day of the shop), when the shop changes faster than it learns, or when exploration
(ε = 0.2 random orders) is too costly to do in a real shop.

## 3. What was measured

Regret = optimum (value iteration) − score, in tenge, under the exact endless-shop scoring rule.

**Lecture shop (K = 0), 10 seeds:**

| route | regret mean | score sd | days used |
|---|---|---|---|
| order-up-to sweep | 0.0 | 0.0 | 33,000 |
| value iteration | 0.0 | — | 0 (25,476 backups) |
| Q-learning | 39.2 | 41.5 (min 8,341.5, max 8,460.2) | 100,000 |

**Shop with fee K = 200, 10 seeds:**

| route | regret mean | score sd | days used |
|---|---|---|---|
| order-up-to sweep | 983.3 | 0.0 | 33,000 |
| value iteration | 0.0 | — | 0 (24,882 backups) |
| Q-learning | 86.2 | 108.2 (min 5,691.6, max 6,044.3) | 100,000 |

**Equal budgets (K = 200, 10 seeds), regret mean / max:**

| days | Q-learning | sweep (days actually used) |
|---|---|---|
| 1,000 | 641.8 / 1,424.8 | 1,004.2 / 1,192.5 (2,200) |
| 3,000 | 351.4 / 747.6 | 1,004.2 / 1,192.5 (2,200) |
| 10,000 | 204.6 / 687.3 | 1,004.2 / 1,192.5 (9,900) |
| 30,000 | 46.2 / 135.5 | 983.3 / 983.3 (29,700) |
| 100,000 | 86.2 / 373.9 | 983.3 / 983.3 (99,000) |

Q-learning's mean regret was below the sweep's at every budget.

**Why K = 200.** In Part 4a the best order-up-to rule loses 54.3 at K = 50, 352.1 at K = 100 and 983.3 at K = 200.
At 50 the gap is small compared to Q-learning's spread, so it would prove nothing; at 200 the loss is clear
(about 16 % of the optimum 6,065.5) but the shop is still profitable. It is also the fee the README uses.

**Why regret, not score:** it is measured against a known optimum, so "how far from the best" is directly readable,
and it stays meaningful when scores get small or negative with a fee. **Why the same seeds:** every route then sees
the same demand sequences, so differences come from the route, not from luck. Anyone can reproduce all of this by
running the notebook top to bottom (only sec/run depends on the machine).

## 4. The choice, and what would reverse it

**Recommendation:** for a manager who **knows the demand distribution and the costs** (can write down P and R),
use **value iteration**. It is exact (regret 0.0), deterministic, costs 0 days of the shop and about 25 thousand
cheap backups (0.01 s per run, against 1.09 s for one Q-learning run, at K = 200), and it finds the (s, S) structure when a fee makes it pay off.
Against the sweep it wins by 983.3 tenge at K = 200; against Q-learning by 86.2 on average and up to 373.9 in the
worst seed — while Q-learning needed 100,000 days (about 274 years of a real shop).

For a manager who **does not know the demand** but has a good **simulator** of the shop, Q-learning is the second
choice: it beat the sweep at every budget at K = 200 (e.g. 46.2 vs 983.3 at ~30,000 days).

**What would reverse the choice:**

- **No model and no fee (K = 0):** the optimal policy is order-up-to-4, so the simple sweep is exact (regret 0.0)
  and cheaper and more stable than Q-learning (regret 39.2, sd 41.5). Then the sweep is the best choice — and it is
  also the easiest to explain to a manager.
- **No model, no simulator, only real days:** none of the sample routes is realistic. With ~1,000 days (≈3 years)
  Q-learning's regret is still 641.8 on average and up to 1,424.8. Then I would rather estimate the demand
  distribution from sales data and run value iteration on that estimated model.
- **Very large state space** (many products, delivery delays): the table in value iteration becomes too big, and a
  sample-based / approximate method becomes necessary.

## 5. What this comparison cannot settle

- Only **10 seeds** and **one shop** (one demand distribution, one capacity), and only one changed condition
  (K = 0 and K = 200 in the full comparison).
- I did not vary Q-learning's α, half-life or ε. The non-monotone result (46.2 at 30,000 days vs 86.2 at 100,000)
  shows the learner's settings and luck matter; with sd 108.2 at 100,000 days, the difference between 30,000 and
  100,000 days is smaller than the spread, so it is **not** a finding.
- Q-learning vs value iteration at K = 0 (39.2 regret, sd 41.5) is about one standard deviation — a real but small
  gap. The sweep vs Q-learning gap at K = 200 (983.3 vs 86.2) is far larger than the spread, so that ranking is solid.
- Value iteration is "exact" only for the model it is given; I did not test what happens when the model is
  slightly wrong (e.g. demand probabilities estimated from 1 year of data).
- Wall-clock times are from one machine and only indicative.

**Next runs:** more seeds (e.g. 50), several fees between 50 and 400, a sweep over ε and α, and value iteration on
a *mis-estimated* model scored in the true shop. This makes my recommendation conditional: value iteration wins
**if the model is right**; how fast it loses when the model is wrong is not measured here.

## 6. AI-use declaration

I used Claude (Anthropic) as an assistant in this assignment. I used it to help me understand the task and the
starter code, to draft the structure of `DECOMPOSITION.md` and this document, and to help write the three small
functions (`bellman_backup`, `epsilon_greedy`, `q_update`). I checked the functions with the supplied
`check_bellman_backup` and `check_q_learning`, and I can explain each line: the backup is the Bellman optimality
lookahead Q = R + γ·P·V, ε-greedy explores only among legal orders, and the update moves Q(s,a) towards
r + γ·max Q(s',·) and always bootstraps because the shop has no terminal state.

I chose the fee K = 200 myself from the Part 4a table. All numbers in this document were copied from the outputs
of my own notebook run (they are also in `results.json`); none were produced by the AI. The principles I cite
(contraction of the Bellman operator, bias of a restricted policy class, noise of sample updates and the need for a
decaying step size) are ones I studied in the lectures and can explain.
