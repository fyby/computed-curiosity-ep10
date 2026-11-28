# We gave 10,000 pendulums more arms — simulation code

Source code for episode 10 of **Computed Curiosity** (the sequel to episode 5, "10,000 Double Pendulums Start 0.0001° Apart",
https://github.com/fyby/computed-curiosity-ep05). Every number in the video comes from `results/RESULTS.json`, produced by `run.py`.
Every swinging pendulum in the video is drawn from the 64-bit trajectories written here (`results/film/*.u16`, angles at 60 fps).

**The question:** a 1-arm pendulum is perfectly predictable; a 2-arm one goes chaotic in about 10 s. What happens with 3, 5, 8 … 34
arms? Does chaos win faster, and is there a limit? And what about Fibonacci arm lengths (a viewer's suggestion)?

## What is computed

* **The model:** an ideal n-arm pendulum: n equal point masses on n weightless rigid rods, frictionless hinges, no air,
  g = 9.81 m/s². **Fixed reach: every chain is 2 m from pivot to tip** (more arms = shorter arms). Equations: Lagrange with the
  mass matrix M_ij = μ_ij l_i l_j cos(θ_i − θ_j) (Konishi & Yanagita, Phys. Rev. E 108, 014204, 2023, Eq. 11), solved by Cholesky
  at every right-hand-side evaluation. n = 2 is exactly the episode-5 double pendulum.
* **Integrator:** classical 4th-order Runge–Kutta, fixed step, 64-bit floats, `nchain/nchain.c` (C, Grand Central Dispatch).
  Steps: film fans 1/9600 s (shortest arm ≥ 25 cm) or 1/19200 s; statistics 1/38400 s with a 1/76800 s check run.
* **Start:** released from rest as a straight chain at 120° from the downward vertical; in a fan of P chains the lowest arm of
  chain k is offset by k × 0.0001°/(P − 1). **Time to chaos** = the first time any tip is more than 20 cm from chain 0's tip
  (episode 5's split rule).
* **E1 rounds (fans):** 1, 2, 3, 5, 8, 13, 21 arms (10,000 chains each), 34 arms (2,000), 6 equal arms and 6 Fibonacci arms
  (lengths ∝ 1, 1, 2, 3, 5, 8, both orders).
* **E2 sweep:** 1–10, 12, 13, 16, 21, 24, 34 arms, pairs 0.0001° apart at 41 release angles (100°–140°).
* **E3 dial:** pairs 10⁻¹ … 10⁻¹³ ° apart at the 41 angles, 2–34 arms. **Only 10⁻¹ … 10⁻¹⁰ ° are used:** below about 10⁻¹¹ ° the
  starting difference is a few steps of a 64-bit number near 120° (one step ≈ 2.5 × 10⁻¹⁴ °) and single split times change with
  the step size.
* **E4 Fibonacci:** 3–8 arms, both orders, equal masses and masses ∝ length, 41 angles.
* **E5 Lyapunov exponent** (Benettin, 60 s, 11 release angles); **E6 tip speed**; **E7 burst** (tip distance of a pair every 0.01 s).

## Results (in our simulation; `results/RESULTS.md` has every key)

| arms | fan split (120° start) | median of 41 starts |
|---|---|---|
| 1 | never in 60 s | never |
| 2 | 10.09 s | 9.84 s |
| 3 | 6.64 s | 6.41 s |
| 5 | 4.10 s | 4.29 s |
| 8 | 3.82 s | 3.52 s |
| 13 | 2.72 s | 3.01 s |
| 21 | 2.72 s | 2.68 s |
| 34 | 2.42 s | 2.60 s |
| 55 (bonus, 1,000 chains) | 2.77 s (2.98 s at half the step) | 2.72 s (2.80 s at half the step) |

* Past about 13 arms the medians stay at 2.6–3.0 s ("the speed limit"). We found no published curve of
  time to chaos against the number of arms; this is our result.
* In the first ~2 s no pair's tip distance grows even tenfold, for any arm count (burst onset 2.13–2.49 s); with
  many arms the growth then comes in bursts (21 arms: ×1,000 in 0.2 s).
* Seconds bought per factor of 10 in starting precision (median curve, 10⁻¹ … 10⁻¹⁰ °): 2 arms 1.72 s, 21 arms 0.094 s,
  34 arms 0.070 s.
* Fibonacci 6 arms, longest arm at the pivot: split 3.02 s vs equal arms 3.72 s (120° start); medians 3.37 vs
  3.86 s; longest arm at the tip 3.58 s; with 7 or 8 arms the long-at-pivot order is slower than equal arms
  and the long-at-tip order faster; with masses ∝ length the 6-arm advantage disappears (3.83 s).

## Checks (`python run.py validate`; RESULTS.json `checks`)

| | check | result |
|---|---|---|
| V1 | n = 2 at episode 5's step reproduces its split | 10.0929 s vs 10.0927 s |
| V2 | 0.5° swings along the linear normal modes (3 and 8 arms) vs the generalised eigenproblem | ≤ 0.09% |
| V3 | scipy DOP853 (rtol = atol = 1e-12) with a separately written right-hand side, 3 and 8 arms | same split to < 1 ms |
| V4 | every sweep point at dt/2 | medians move ≤ 0.014 s (single starts up to 0.47 s) |
| — | energy of every fan chain | relative error ≤ 8.5e-07 |
| — | the 3-arm fan run twice is bit-identical (SHA-256) | True |
| — | precision-row fans (film) at dt and dt/2 | agree to ≤ 5 ms |

## Run it

```
pip install -r requirements.txt
make all            # about 2 hours on a 10-core Apple M4 (clang with blocks; macOS)
```
`run.py` stages resume from `results/stages/*.json`; set `GIT_COMMIT=<sha>` when running outside a git checkout. The 55-arm bonus round is a separate stage (`python3 run.py bonus55`, ~28 min; log in `bonus55.log`); `all` runs it before `results`. `python3 run.py roundcheck` re-runs each round's extreme pair (8/13/21/34 arms) at the fan step and half of it (results/stages/roundcheck.json; largest change 0.17 s, 21 arms). `pilot/` holds the
exploratory scripts used before the production run.

## Known limits

Point masses on weightless rods, no friction, no air, ideal hinges; the 2 m reach is fixed (times scale with √(length) only if the
20 cm threshold scales too); the straight 120° start has 75% of each chain's maximum energy, which is 1.50 → 0.77 ×
(total mass × reach × g) from 1 to 34 arms; the 20 cm threshold is our choice; single many-arm trajectories are step-size sensitive
(statistics are not).

Code: MIT (LICENSE). Data and figures: CC BY 4.0. Written with AI assistance and checked against independent solvers and an
independent fact-check.
