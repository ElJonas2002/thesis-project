# O4: action expert and superquadric injector, summary of the checks

Not a review: a short summary of the O4 checks that review R4 verified (`O4_sq_policy_REVIEW.md`). Plan: `code_review/PLAN_O4_SQ_POLICY_2026-12-14.md` (not in git). Branch `o4-sq-policy`, commits `bd65244..7f17af4`.

## Parity with DexGraspVLA

| Check | Result |
|---|---|
| Action expert, full size (width 1024, 12 blocks), same weights as the original | max difference 0.0, with 1 370 and with 2 739 condition tokens; 130 207 757 parameters |
| Action expert, small fixture recorded with timm 1.0.12 | within 1e-5; the new timm `RmsNorm` makes the test fail |
| Observation encoder, same weights as the original | max difference 0.0 |
| DDIM scheduler settings | same as the original's config |

## Tests

- 236 tests pass (88 before O4). flake8 clean at 100 columns.
- All 78 placements of the injector in 12 blocks give exactly the base actions before training.
- R4 broke the code in 19 ways: the tests caught 14. The other 5 are caught by 4 tests added afterwards (`431d892`); each was checked against its breakage by the coordinator, not re-reviewed.

## W4.7: does the injector use the geometry? (synthetic task)

The goal of each action chunk is told only by the superquadrics: the object's centre (3 values), yaw (2) and width (1). A small base (width 256, 12 blocks) is trained without them, frozen, and the injector is trained with correct or with shuffled superquadrics. Error: mean absolute error of the last action against the goal, on 1 024 held-out objects, relative to the base's. Limits, fixed before the runs: correct ≤ 50 %, shuffled ≥ 90 %, for each of 3 seeds.

Acceptance run, default blocks 9–12, seeds 0–2: correct 59 %, 59 %, 58 %; shuffled 100 %. **Missed.**

Confirmation run (owner approval), seeds 3–5, criteria written before the run:

| Injection after blocks | Steps | Seed 3 | Seed 4 | Seed 5 | Shuffled | Verdict |
|---|---|---|---|---|---|---|
| 1–4 | 4 000 | 30 % | 28 % | 30 % | 100 % | pass |
| 5–8 | 4 000 | 44 % | 43 % | 42 % | 100 % | pass |
| 9–12 | 4 000 | 46 % | 58 % | 58 % | 100 % | fail |
| 9–12 | 16 000 | 26 % | 41 % | 40 % | not run | diagnostic only |

- No condition in seeds 3–5 learned both yaw values.
- At blocks 9–12, more steps help position and width; yaw stays unlearned in seeds 4 and 5.
- Synthetic task and small expert: it says nothing about grasp success.
