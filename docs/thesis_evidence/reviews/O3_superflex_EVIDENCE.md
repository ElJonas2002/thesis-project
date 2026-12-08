# O3 evidence: SuperFlex moved into `dsqvla` (2026-12-07 → 2026-12-08)

Short record of the checks behind [THESIS_RESULTS.html §8](../THESIS_RESULTS.html#superflex). The independent reviewer R3 re-ran or re-checked every number here ([O3_superflex_vendoring_REVIEW.md](O3_superflex_vendoring_REVIEW.md)). The working files (scripts, logs, CSVs) stay in the git-ignored `code_review/evidence/O3/`.

## What changed

| Commit | Change |
|---|---|
| `8f27c88` | Reference outputs saved from the **original** SuperFlex code, before any change: `dsqvla/tests/fixtures/superflex_golden.npz` |
| `75929ef`, `6743bff` | SuperFlex network copied into `dsqvla/decomposition/superflex/` (MIT licence kept) and cleaned up; parity tests |
| `e5d759e`, `62b5a3d` | Pipeline switched to the copy; checkpoints `robust`, `unsup_robust`, `base` in `models/superflex/` |
| `d546deb`, `ac01e24` | `scripts/eval_segmentation.py` runs without ROS; old geometric and U²-Net front-ends restored for it |
| `3808a0a`, `d59a1e2`, `03238cf` | R3 follow-ups: CPU tests, full list of changes, PVCNN licence, wording |
| `fe0c6ac` | Original `superflex/` folder removed (16 files that were never in git are archived, with sha256, in the O3 evidence) |

## Checks

**1. Same network outputs** (`dsqvla/tests/test_superflex_parity.py`). Both versions run with deterministic cuDNN and TF32 off, because with PyTorch's defaults the original code alone varies by up to 3.4e-3 between identical calls.

| | Copy vs original | Original vs itself |
|---|---|---|
| Superquadric parameters | ≤ 1.1e-5 | ≤ 1.6e-5 |
| Point-to-primitive assignment | ≤ 3.8e-5 | ≤ 5.9e-5 |

R3 also ran both side by side: bit-identical on CPU (float64), except the rotation at 4e-16. It broke the copy on purpose in 5 ways; the test caught all 5.

**2. Replay of a recording** (`logs/dsqvla/20261130_153437/camera.db3`, fixed box, 33 saved frames; baseline = original code at `8f27c88`).

| Run | Object, primitive and selection fields | Largest parameter difference |
|---|---|---|
| Default cuDNN, rule from O1 (≤ 2 × noise of two baseline runs) | equal on 33/33 | `bend_k_x` 4.1e-4 vs limit 3.6e-4: **fails** |
| Deterministic cuDNN, rule fixed before the run (≤ 1e-4 + 1e-5·\|value\|) | equal on 33/33 | 6.7e-6 (original vs itself: 4.8e-6): **passes** |

The first failure is GPU noise: it is 3.7e-5 of the value, it is above the frame's noise on 16 of 32 frames (a random pattern), and O1 measured 6.3e-4 noise for the same field. The second run removes that noise and shows no change.

**3. Speed** (median per frame): replay 10.9 FPS (original 10.8 and 11.7); live with the D435 and the prompt "coffee cup", 300 frames: 6.4 FPS (original 6.2).

**4. Benchmark** (`eval_segmentation.py`, GraspNet scene 90, 8 frames, against the 2026-11-03 results): segmentation, point-cloud and plane metrics are **identical** for geometric, u2net-v2, u2netp-v1 and fastsam-x. SuperFlex metrics differ by ≤ 0.5 % where the random state of the shared runner matches the 2026-11-03 run, and by 1–9 % where it does not (changing only the seed gives up to 17 %).

**5. Tests and lint:** 88 tests pass on the GPU; on CPU 84 pass and 4 GPU tests are skipped; `flake8` clean. A fresh clone without `superflex/` passes the tests and replays 100 frames.

## Limits

- The copy is not bit-identical on the GPU: frozen parameters change PyTorch's attention kernel path (about 3e-6 per layer) and the voxelization adds in a varying order.
- The replay covers one recorded static scene; the live run is one scene with one prompt.
- `fastsam-s` was not re-run (weights not on disk). That `base` is upstream's `superdec` download is assumed from its config, not checked.
- The R3 follow-ups (`3808a0a`, `d59a1e2`, `03238cf`) were checked by the coordinator, not re-reviewed by R3.
