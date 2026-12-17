# R4 review: PLAN-DSQ-04, commits `bd65244..fb62f36` (round 1)

- **Reviewer:** R4, independent (did not write the code). Read-only; this file is the only write.
- **Date:** 2026-12-14. Branch `o4-sq-policy`, HEAD `fb62f36`. timm 1.0.30, diffusers 0.43.0, torch 2.14.0.
- **Scratch work:** `/tmp/claude-1000/s/129367994611/scratchpad/r4/` (full-size parity script, mutation copy). Nothing in the repo was changed.

## Verdict: ACCEPT-WITH-LIMITS

The code does what §2 says. It matches the original bit for bit at full size, refuses bad placements, and starts equal to the base at all 78 placements. 14 of 19 deliberate breakages fail the tests. There is no Must finding.

Limits:
1. **W4.7 as specified (blocks 9–12, the default) is not met.** The mechanism is confirmed only at blocks 1–4 and 5–8, on a synthetic task with a small expert (width 256). Yaw (2 of the 6 goal values) is not learned in any confirmation condition, so a PASS there does not mean "all the geometry".
2. Five breakages go undetected (S1–S4). The code itself is right on these points (checked by hand), but the tests would not protect it.

## 1. Commands and results

| Check | Command (summary) | Result |
|---|---|---|
| Tests | `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=$PWD .venv/bin/python -m pytest -q dsqvla/tests scripts/tests` | **232 passed** in 19 s |
| Lint | `.venv/bin/flake8 --max-line-length 100 --max-complexity 10 dsqvla/policy` + the 6 new test files | **0 findings** |
| Golden fixture | `test_outputs_match_dexgraspvla` (atol 1e-5), `test_parity_check_detects_the_new_timm_norm` | pass; the RmsNorm swap fails the parity test (mutation M1) |
| Full-size parity | `r4/full_parity.py`: the original `TransformerForActionDiffusion` (width 1024, depth 12, 8 heads, 13-d actions, weights +0.05·N(0,1) noise); its `RmsNorm` replaced by my own restatement of timm 1.0.12's formula `x·rsqrt(var_unbiased(x)+eps)·w`, not by `SimpleNorm`; same state dict loaded into `ActionExpert`; CPU fp32, batch 2 | n_cond 1370: max diff **0.0**; n_cond 2739: max diff **0.0**. `load_state_dict(strict=True)`: all keys matched. 130 207 757 parameters each; 264 vs 263 entries (`_dummy_variable`) |
| Obs encoder parity | `evidence/O4/W4.3/obs_parity.py` | all keys matched, max diff **0.0**, shapes (2, 33, 1024) |
| Scheduler | `DexGraspVLA/controller/config/train_dexgraspvla_controller_workspace.yaml:26-52` vs `diffusion_policy.py:79-82` | same: 50 train steps, betas 1e-4..0.02, `squaredcos_cap_v2`, clip, `set_alpha_to_one`, offset 0, epsilon, 16 inference steps |
| freeze_base, real encoder | built from `config.yaml` (SMALL, wrist on, stub DINOv2), `freeze_base(); train()` | trainable outside the injector: none. Train-mode modules outside the injector: only `action_scaler` (no parameters, no effect) |
| W4.7 numbers | recomputed from `confirm_results.json` | all match plan §11 (table in §5) |

Limit of the parity check: the original imports `Attention` and `Mlp` from the installed timm 1.0.30, the same classes dsqvla uses. A change in those classes between timm 1.0.12 and 1.0.30 would therefore not show here. The golden fixture, recorded with real timm 1.0.12, covers that at small size. I did not install timm 1.0.12.

## 2. Mutation tests

Mutated in a copy (`git archive fb62f36 dsqvla`); the copy's baseline was 212 passed, 9 skipped (tests that need files outside `dsqvla/`).

| # | Breakage | Caught? | Failing tests |
|---|---|---|---|
| M1 | `SimpleNorm` → timm 1.0.30 `RmsNorm` (`action_expert.py:19`) | **yes** | golden parity |
| M2 | injector output weight not zero-initialised (`sq_injector.py:64`) | **yes** | untrained = base; all 78 placements |
| M3 | inject before the block, not after (`action_expert.py:129-131`) | **yes** | 5 × `injection_happens_after_exactly_the_chosen_blocks` |
| M4 | `present` gate ignored (`sq_injector.py:70`) | **yes** | `object_without_primitives_gets_exactly_the_base_action` |
| M5 | feature mask ignored before pooling (`sq_injector.py:47`) | **yes** | `padding_content_does_not_matter` |
| M6 | masked max-pool → masked sum-pool (`sq_injector.py:51`) | **no** | — (see S4) |
| M7 | `unscale` drops `+ centre` (`diffusion_policy.py:40`) | **yes** | 3 tests in `test_diffusion_policy.py` |
| M8 | `freeze_base` leaves the expert trainable (`diffusion_policy.py:94`) | **yes** | `training_the_injector_leaves_the_base_untouched` |
| M9 | frozen expert left in train mode (`diffusion_policy.py:102`) | **yes** | same |
| M10 | `freeze_base` leaves the obs encoder trainable (`diffusion_policy.py:93`) | **no** | — (S1) |
| M11 | sites one block short (`sq_injector.py:88`) | **yes** | default config; 78 placements |
| M12 | refusal allows `last = depth + 1` (`sq_injector.py:83`) | **yes** | refusal (10, 4), (13, 1) |
| M13 | `@torch.no_grad()` removed from `predict_action` (`diffusion_policy.py:124`) | **no** | — (S3) |
| M14 | frozen obs encoder left in train mode (`diffusion_policy.py:101`) | **no** | — (S1) |
| M15 | bend arc uses the wrong half-axis (`sq_features.py:67`) | **yes** | 3 feature tests |
| M16 | cross-attention dropout also in eval (`action_expert.py:62`) | **yes** | parity, dropout, injector tests |
| M17 | time embedding sin/cos swapped (`action_expert.py:40`) | **yes** | golden parity |
| M18 | side branch restarted at every site (`action_expert.py:127`) | **no** | — (S2) |
| M19 | colour jitter also in eval (`obs_encoder.py:48`) | **yes** | 4 × `every_input_reaches_its_own_tokens` |

**14 of 19 caught.** All survivors are test gaps; the shipped code is correct on each point.

## 3. Licence and provenance

- `dsqvla/policy/LICENSE` carries the full MIT text with RDT's line `Copyright (c) 2024 TSAIL group` (checked against RDT's `LICENSE` on GitHub `main`), and names `models/rdt/blocks.py @ cd79363` as the source. Correct.
- **No DexGraspVLA code was copied.** Comparing every line longer than 25 characters (indentation stripped) with all of `DexGraspVLA/**/*.py` finds only class names (`TimestepEmbedder`, `CrossAttention`, `RDTBlock`, which are RDT's), imports and `self.obs_encoder = obs_encoder`. The structure differs too: a frequency buffer, `unflatten`/`chunk` heads, no `ModuleAttrMixin`, no attention masks or attention-map path, a different init loop, and the obs encoder written from scratch. The parameter names match on purpose, for weight loading, as allowed.
- `requirements.txt`: adds only `timm==1.0.30` and `diffusers==0.43.0`, with a comment, and both equal the installed versions. `omegaconf==2.3.1`, `scipy` and `torchvision` were already listed.

## 4. Design vs plan §2

| Item | Result |
|---|---|
| Refusals | `SQInjector` raises for `n<1`, `start<1`, `start+n−1>depth`, and the message names the range (`sq_injector.py:82-85`). Tested: (0,4), (10,4), (13,1), (9,−1), (9,0). `n_blocks: 0` in the config builds no injector (`build.py:32`), tested. |
| 78 placements | 78 pairs, each starts **bit-identical** to the base (`torch.equal`). Injection after exactly the chosen blocks, and the earlier blocks unchanged, tested for 5 pairs. |
| Cameras | 1 370 / 2 739 tokens at 518², tested. No wrist weights when off. A missing or extra `wrist_rgb` raises. |
| 22 features | Layout covers 0–21 once. The bend arc uses the half-axis along the bending axis: checked against `deformable_sq.BENDING_ROLES` (`w` = the named axis, `γ = k·w`), correct. |
| freeze_base | Freezes the encoder and the expert, and keeps both in eval through later `train()` calls (`diffusion_policy.py:84-103`); checked with a real `ObsEncoder`. `base_frozen` is not saved in the state dict, so `freeze_base()` must be called again after reloading (worth one line in the docstring). |
| predict_action | `@torch.no_grad()`; geometry encoded once per chunk, not per DDIM step. |

## 5. W4.7 evidence

- `confirm.py` (mtime 19:22) predates `confirm_results.json` and `confirm.txt` (20:27), which fits "criteria written before the run". `confirm.py` reuses `synthetic.py`'s task, metric, base training and limits, with new seeds 3, 4, 5. Its `STEPS` override works, because `train` reads the global of the `exec` namespace.
- Recomputed from `confirm_results.json` (correct/base, %): A 29.9 / 28.5 / 30.5; B 43.8 / 43.4 / 42.3; C 46.3 / 57.7 / 58.2 (mean 54.1); D 26.3 / 41.1 / 40.4 (mean 35.9); shuffled 99.8–100.2. **All plan §11 numbers match.**
- Verdicts follow the docstring rules: A PASS, B PASS, C FAIL (58 % > 50 %), D "slow" (35.9 % ≤ 50 %). The per-value "not learned" table in §11 also matches `confirm.txt`.
- **Honesty:** the plan does not hide the miss. The header (line 4), §11 row (line 272) and "W4.7 in detail" all say that 9–12 fails, and the §6 rule "do not change the limits" was kept. Two places say more than the data supports (S5).

## 6. Findings

### Must

None.

### Should

- **S1** `dsqvla/tests/test_sq_injector.py:72-76, 184-196`: the freeze test uses `TokenEncoder`, which has no parameters and no dropout, so "obs encoder trainable" (M10) and "obs encoder in train mode" (M14) pass unnoticed. Real training uses `ObsEncoder`, with millions of trainable weights. Add one `freeze_base` test with `ObsEncoder` + `StubDino`.
- **S2** `dsqvla/policy/action_expert.py:127`: nothing checks that the side branch carries over from block to block (§2.2: `side = side + …`). Restarting it at every site (M18) passes. Add a test that `start` is called once per forward.
- **S3** `dsqvla/policy/diffusion_policy.py:124`: no test asserts that `predict_action` output has no grad (M13).
- **S4** `dsqvla/policy/sq_injector.py:51`: max-pool vs sum-pool (M6) is not pinned. Both are order- and padding-invariant, but §2.2 says max. A small test, e.g. duplicating one primitive must not change the output, would pin it.
- **S5** `code_review/PLAN_O4_SQ_POLICY_2026-12-14.md:272, 301, 327`:
  (a) W4.7 as accepted in §3 (default blocks 9–12) is **not met**. The W4.8 documents should say "acceptance missed at 9–12; confirmation met at 1–4 and 5–8", not only "confirmation passes".
  (b) Line 301, "can carry all the geometry: early placement learns every value", rests on seed 0 only. In seeds 3–5 no condition learned both yaw values (A: one yaw value ≥ 0.6 in each seed; B: both ≥ 0.78). Passes A and B are means over 6 values that leave yaw unlearned.
  (c) Line 327, "slow, not never": true for x, y, z and width, but at 16 000 steps yaw stays unlearned in seeds 4 and 5 (0.83/0.80, 0.79/0.78), and D has no shuffled control.
- **S6** `dsqvla/policy/config.yaml:25-26`: the default `start_block: 9, n_blocks: 4` is the placement that failed W4.7. The comment should say so, so that nobody trains with it by default.
- **S7** `dsqvla/policy/LICENSE:1-2`: RDT's `models/rdt/blocks.py` opens with a Meta header ("Copyright (c) Meta Platforms…", from DiT/GLIDE/MAE). As far as I know, DiT's own repository is CC BY-NC 4.0; I did not check that here. dsqvla's code is a rewrite, and the sinusoidal step embedding is a standard formula, so the risk is low. Still, the provenance note should mention the header for completeness. This is a reading, not legal advice.
- **S8** `dsqvla/policy/obs_encoder.py:17,23`: `torch.hub.load('facebookresearch/dinov2', …)` is not pinned to a commit or tag. For reproducible checkpoints, pin it (`facebookresearch/dinov2:<ref>`).
