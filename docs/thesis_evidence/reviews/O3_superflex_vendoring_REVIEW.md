# R3 — independent review of O3 (SuperFlex vendoring), 2026-12-08

Reviewer: R3 (did not write the code). Scope: commits `1e2bdbb^..ac01e24` (8 commits), plan PLAN-DSQ-03 (§1, §2, §7, §10, Status line), evidence `code_review/evidence/O3/`. I only read the repository; the only file I wrote is this one. My scratch scripts are in `/tmp/claude-1000/s/499953811069/scratchpad/r3/`.

## Verdict: **ACCEPT-WITH-LIMITS**

The vendored network is faithful. I compared upstream's Python code and the vendored code in the same process, with the same weights and the same (byte-identical) kernels:
- Decoder and heads on CPU in float64: **bit-identical** for all 3 checkpoints. The one exception is `rotate`, at 4e-16, which comes from the dropped second quaternion normalisation.
- Full model on GPU (deterministic cuDNN): ≤ 2.8e-5 on `assign_matrix` and ≤ 5e-6 on everything else. That is within run-to-run noise.

All tests and lint pass as stated. Nothing I found changes behaviour, so there is no Must. The limits are a documentation gap, a test gap, a licence-attribution gap and an evidence gap (Should 1–5). They should be closed before or with W3.6, because after W3.6 the vendored copy is the only reference left.

Counts: **Must 0, Should 5, Nit 8.**

## What I ran

| Command / check | Result |
|---|---|
| `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=$PWD .venv/bin/python -m pytest -q -rs -p no:cacheprovider dsqvla/tests scripts/tests` (GPU) | **77 passed**, 0 skipped, 5.4 s |
| same with `CUDA_VISIBLE_DEVICES=` | **73 passed, 4 skipped** (3× `test_superflex_parity.py:52`, 1× `:68`, reason "the PVCNN ops need a CUDA GPU") |
| `flake8 --max-line-length 120 --max-complexity 10 dsqvla/decomposition/superflex dsqvla/tests` | clean |
| `flake8 --max-line-length 120 --max-complexity 15 scripts/eval_segmentation.py scripts/retired_frontends scripts/tests` | clean |
| `flake8 … dsqvla` (whole package) | only the known E501 at `dsqvla/planner/dsqvla_planner.py:178` |
| `diff -r superflex/superflex/functional/src dsqvla/decomposition/superflex/pvcnn/src` | identical; `superflex/` unchanged since `b4d7316` (`git diff --quiet b4d7316 HEAD -- superflex`) |
| `r3/parity.py`: upstream `superflex.superflex.SuperFlex` (its `functional` replaced by the vendored ops, since the kernel sources are identical) vs `load_superflex`, GPU, deterministic | state_dict keys = checkpoint keys (112/112, 112/112, 106/106); checkpoint `layers.layers.{0,1,2}.*` identical; vendored layers are one shared module; output max diff ≤ 2.0e-5 / 1.9e-5 / 2.8e-5 (`assign_matrix`), ≤ 5e-6 on everything else |
| `r3/parity_cpu.py`: upstream `TransformerDecoder` + `SuperFlexHead` vs vendored `QueryDecoder` + `SuperFlexHead`, CPU float64, identical point features | **0.0** on every key except `rotate` (4–6e-16); a sinusoidal PE built on CPU differs from the checkpoint buffer by 9.5e-7, but the buffer is overwritten on load |
| `r3/parity2.py`: why the GPU decoder layer was not bit-identical | Identical parameters gave a 2.9e-6 difference. After `u.requires_grad_(False)` the difference is **0.0**, so it comes from a different PyTorch kernel path, not from the port (see Should 2) |
| `r3/mutate.py`: does the parity tolerance catch wrong ports? | caught: (z,x,y)→(x,y,z) bending order (`bending_k`), no positional encoding, 2 instead of 3 layers, dropout on (train mode), quaternion (x,y,z,w) order; not caught: `SHAPE_MIN` + 1e-4 (as designed: atol = 1e-4) |
| `_check_supported` on modified robust config (CPU) | rejects `masked_attention`, `swapped_attention`, `pos_encoding_type` ∈ {learnable, none}; accepts `deep_supervision=True` (upstream ignores it at inference too) |
| CPU, CUDA hidden: import / load / forward | importing does not import `torch.utils.cpp_extension`; `load_superflex(base, 'cpu')` works; forward raises `RuntimeError: the SuperFlex PVCNN ops need a CUDA GPU` |
| `torch.nn.TransformerDecoderLayer` (torch 2.14.0) signature and `forward` read from the installed source | defaults dropout 0.1, `F.relu`, eps 1e-5, `norm_first=False`, bias; post-norm branch = upstream `DecoderLayer` with `swapped_attention=False` |
| `r3/astcmp.py`: AST of `scripts/retired_frontends/*` vs `git show fa992f6:…/bgrem_utils.py` and `git show 7910c47^:…/u2net.py` | `snap_to_colour`, `label_blobs` identical; `guided_filter` differs only by `box = lambda` → `def box`; `u2net.py` identical (docstrings stripped); old u2net = `runs/…/legacy/u2net.py` byte for byte |
| `compare_deterministic.py` re-run on the det_* run folders, which still exist in this session's scratchpad | reproduces `W3.5/compare_deterministic.txt` exactly (4.77e-6 / 6.68e-6, PASS) |
| `code_review/evidence/O1/compare_golden.py` re-run on base1/base2/new1 | stdout identical to `W3.5/compare_o1_rule_default.txt`; stderr: `FAIL: … fields above noise {'bend_k_x': 0.000411…}`; per-frame count: 16 frames above their own noise (README: "16 of 32") |
| `r3/rel.py`: W3.7 relative `sf_*` diffs vs Nov 3 CSV | geometric L1 3.1e-4 / L2 1.4e-3 / F 4.4e-3; u2net-v2 3.3e-5 / 1.3e-4 / 5.6e-4; fastsam-x n_sq 8.7e-2; seed-1 control n_sq 0.17, L1 0.10, F 0.041; non-`sf_` metrics 0. All match the README |
| W3.5 timings CSV medians (skipping 25 frames) | 92.2 / 85.3 / 91.6 ms; live 162.1 / 156.8 ms. All match the README |
| sha256 of fixture and checkpoints | fixture `0c0408f3…70b4` as stated; `models/superflex/*/ckpt.pt` = `superflex/checkpoints/*/ckpt.pt`; configs identical |
| `~/.cache/torch_extensions/py312_cu130/_pvcnn_backend_superflex/build.ninja` | built from `dsqvla/decomposition/superflex/pvcnn/src/` |

## Findings

### Must
None.

### Should

**S1. W3.4(c) CPU tests were not written, and the plan does not list them as open.**
- Where: `dsqvla/tests/` (no CPU test touches `dsqvla.decomposition.superflex`). Plan §2 W3.4 row (c); the Status line only says "parity a, b done early".
- Problem: nothing tests that the model builds and loads strictly on CPU, that `_check_supported` rejects unsupported options, that `state_dict` keys equal the checkpoint keys, that importing does not compile the extension, or that a CPU forward gives a clear error. I checked all of these by hand above, and they hold today.
- Consequence: on a CPU-only run the vendored package has no coverage at all; its 4 tests skip. A regression in config handling or the lazy build would go unnoticed until someone runs it on the GPU.
- Fix: add `dsqvla/tests/test_superflex_model.py` (CPU, skip if `models/superflex` is absent) with:
  - for each checkpoint: `load_superflex(…, 'cpu')`, plus `set(model.state_dict()) == set(ckpt['model_state_dict'])`;
  - a parametrised `pytest.raises(ValueError)` for the 3 rejected options;
  - a forward with `point_encoder` replaced by a stub `nn.Module` returning `(B, N, 128)` that checks keys and shapes;
  - a subprocess with `CUDA_VISIBLE_DEVICES=` that imports the package and asserts `'torch.utils.cpp_extension' not in sys.modules`.
  Or record in the plan that (c) was dropped, and why.

**S2. The "Changes from upstream" lists are incomplete.**
- Where: `dsqvla/decomposition/superflex/model.py:7-15`, `point_encoder.py:1-7`, commit `75929ef` message.
- Problem: changes that are real but not documented:
  - (a) `quaternion_to_matrix` (`model.py:75`) no longer normalises a second time. Upstream's `quat2mat` normalised again after `forward` had. The effect is ≤ 6e-16 in float64.
  - (b) `load_superflex` calls `requires_grad_(False)` (`model.py:193`). The old `superflex_utils.load_superflex` did not. I measured that this alone makes PyTorch take a different attention kernel path: about 3e-6 per decoder layer on GPU, and 0.0 once upstream is also frozen. This is the main reason the vendored model is not bit-identical to upstream. It also explains why deterministic new-vs-base (6.7e-6) is a little above base-vs-base (4.8e-6).
  - (c) `Voxelization.forward` no longer `detach()`es `coords`, and `trilinear_devoxelize` always passes `is_training=False` (upstream passed `self.training`).
  - (d) Missing `masked_attention`, `swapped_attention` or `pos_encoding_type` keys now default; upstream raised on them.
  - (e) `point_encoder.py` lists no changes at all, although `Sequential` became a `ModuleList`, `SharedMLP` lost its list/`dim` support and `extra_repr` was dropped.
  - All of these preserve the outputs (verified above).
- Consequence: the owner's criterion "nothing undocumented changed" is not met. A thesis reader auditing the port cannot see why parity is ~1e-5 and not bit-exact.
- Fix: add one bullet per item to the two module docstrings. Optionally add a line to the evidence README: "residual GPU difference vs upstream = MHA kernel path when params are frozen + atomicAdd".

**S3. The `FastSAMSegmenter` docstring misdescribes the live step.**
- Where: `scripts/eval_segmentation.py:194-198`; also the test name `scripts/tests/test_eval_segmentation.py:92`.
- Problem: it says the segmenter is "The live dsqvla segmentation step (`SQDecompositionSystem.step`) with no prompt". In the live step, no prompt means idle: `dsqvla/inference.py:309-314` returns empty masks and never calls `segment_on_table`. The live system always adds the prompt stage (CLIP ranking or box choice, `fastsam_utils.py:72-74`). What the benchmark runs is the live functions with the prompt stage skipped. That is the right choice for a segment-everything benchmark and matches the old node; I verified the logic is equivalent to the old hand copy (same filters, painting order, cleaning and config values), and W3.7's identical segmentation metrics confirm it. Only the description is wrong.
- Consequence: someone could write in the thesis that the benchmark measures exactly what `inference.py` runs. Live latency and masks also include the prompt stage.
- Fix: reword the docstring to "the live segmentation functions (`fit_table` → `segment_on_table` → `paint_labels` → `clean_labels`) with `config.yaml`'s settings and the prompt-selection stage skipped (segment everything); the live step itself idles without a prompt." Rename the test, for example to `test_fastsam_segmenter_uses_the_live_functions_and_settings`.

**S4. PVCNN copyright notice missing (MIT attribution).**
- Where: `dsqvla/decomposition/superflex/pvcnn/src/*` (no header) and `pvcnn/ops.py:4-5` (URL only).
- Problem: the C++/CUDA sources derive from PVCNN (MIT). MIT requires its copyright and permission notice to go with substantial copies. Only SuperFlex's LICENSE is shipped. Upstream SuperFlex already redistributes these files the same way, so vendoring does not make this worse, and the plan already lists it as open. I graded it Should, not Must, for that reason.
- Also unverified: the vendored `LICENSE` is byte-identical to the owner's untracked `superflex/LICENSE`. But `b4d7316` does not track a LICENSE, and I did not check it against GitHub @ `15b63b2`.
- Consequence: incomplete attribution once the repo is published or `superflex/` is removed.
- Fix: before W3.6, add `pvcnn/LICENSE` with PVCNN's MIT text and copyright line, taken from github.com/mit-han-lab/pvcnn, and point `ops.py:5` to it. Also check `LICENSE` against upstream @ `15b63b2`.

**S5. The W3.5 FAIL is not fully recorded in the saved evidence, and the evidence is not in git.**
- Where: `code_review/evidence/O3/W3.5/compare_o1_rule_default.txt`; `.gitignore:26` (`code_review/`).
- Problem:
  - The O1 script prints its FAIL verdict to stderr, which the saved .txt does not contain. The "16 of 32 frames" and "relative 3.7e-5 (11.1 1/m)" figures appear in no saved artefact.
  - I could reproduce all of them only because the run folders still exist in this session's scratchpad, and they will be cleaned up.
  - Because `code_review/` is git-ignored, the claim that the deterministic criterion was "fixed beforehand" cannot be anchored to a commit. File times are consistent with it: `compare_deterministic.py` was last modified at 10:39:36, 10 s after det_base1 started and about 2 min before it could have produced any frame.
- Consequence: the one failing gate in O3 depends on evidence that cannot be re-checked later.
- Fix:
  - Re-run `compare_golden.py … > compare_o1_rule_default.txt 2>&1` (rerunning `compare_golden.py` on the run folders takes seconds, while they still exist).
  - Save the per-frame count, for example `r3/frames.py`.
  - Either un-ignore `code_review/evidence/O3/` or put the evidence README's sha256 in the W3.6 commit message.

### Nit

- **N1** `dsqvla/inference_utils/config.yaml:24`: the comment still says `perception/bgrem_utils.TableParams` (left over from the W3.0 rename). Change it to `decomposition/bgrem_utils.TableParams`.
- **N2** `dsqvla/decomposition/superflex/pvcnn/ops.py:131-140`: `_use_pip_cuda_toolkit` silently has no effect if `torch.utils.cpp_extension` was already imported, because `CUDA_HOME` is read once at import. Building lazily widens that window compared with upstream's import-time set-up. I checked that today neither `dsqvla.inference` nor `ultralytics` imports it. Fix: if `'torch.utils.cpp_extension' in sys.modules` and its `CUDA_HOME` differs from `PIP_CUDA_HOME`, raise or warn with an explanation.
- **N3** `ops.py:158`: an existing `libcudart.so` symlink is kept even when it points to an older `libcudart.so.N` (only `is_symlink()` is checked; inherited from upstream). Compare `os.readlink` and replace the link if it differs.
- **N4** `scripts/download_superflex_checkpoints.sh`: no checksum check, although the sha256 of the 3 files is known (robust `5bd1ba98…`, unsup_robust `4d69c4d3…`, base `4835f7f3…`). Add `sha256sum -c`. This would also settle the open question whether "base" = upstream `superdec`.
- **N5** `model.py:56-57` / `load_superflex`: a checkpoint whose `layers.layers.{0,1,2}` differ would load silently with index 2's weights, because the layer is shared (same as upstream). All 3 kept checkpoints are equal across indices (verified). A one-line equality assert in `load_superflex` would make this fail fast.
- **N6** `point_encoder.py:38`: the defaults `Voxelization(normalize=True, eps=0.0)` are never used; every config passes both. This is minor speculative generality; make them required.
- **N7** `scripts/eval_segmentation.py:45-46` and `scripts/tests/conftest.py:5`: `sys.path.insert` (repo root, not upstream) is still there. It is acceptable for a script, and the W3.3 grep criterion is about upstream, but `python -m scripts.eval_segmentation` with a `scripts/__init__.py` would avoid it.
- **N8** Plan §2 (W3.7 row: "Remove geometric, u2net…") and §10 (D16 recommendation (a)) were not updated to the owner's answer D16 = (b); only the Status line has it. Add an "Answer" row to §10 as was done in §7.

## Assessment of the W3.5 reasoning
- Reproduced: the O1 2×-noise rule fails on `bend_k_x` by a small margin (4.1e-4 vs 3.6e-4).
- The reasoning is sound:
  - The rule takes its noise estimate from just two baseline runs, so a third noisy run lands above it on about half the frames (16 here, reproduced).
  - The plan's own W3.5 acceptance criterion ("parameters within the O1 noise, 6.3e-4") is in fact met: the largest change from the closer baseline is 4.3e-4 (`bend_k_y`).
  - The deterministic replay removes the cuDNN noise and passes a criterion fixed beforehand, with new-vs-base (6.7e-6) close to base-vs-base (4.8e-6).
- My own in-process comparison is stronger than either replay and locates the remaining gap:
  - decoder and heads are bit-identical in float64;
  - the GPU gap comes from the attention kernel path (S2b) plus the voxelization atomicAdd.
- The W3.7 seed-control argument is weak on its own: any change under 17 % would be "explained" by it. But the segmentation, cloud and plane metrics are bit-identical, and the SuperFlex path is covered by the deterministic parity tests, so the conclusion holds.

## Verified as correct
- (a) Upstream `DecoderLayer` (swapped=False, norm_first=False) = `nn.TransformerDecoderLayer(d, h, ff, batch_first=True)`: same defaults and same post-norm forward. Bit-identical on CPU float64 and on GPU with equal `requires_grad`.
- (b) Shared decoder layer `[layer] * n_layers` = upstream's `[decoder_layer for _ in range(n)]`; the checkpoints hold identical tensors at the 3 indices.
- (c) Heads:
  - sigmoid scale; 0.1 + 1.8·sigmoid shape; normalised quaternion → matrix with the same element formula; translation; sigmoid exist; tanh tapering;
  - bending curvature with tapered scales, a thickness of max of the other two axes, a loop limit of length/π, and (z,x,y) order via `ZXY=[2,0,1]`;
  - `atan2(sin, cos)` for the angle.
  - Bit-identical in float64; a wrong order is caught by the parity test.
- (d) Running heads and the projection on the last layer only gives exactly upstream's `outdict_list[-1]`.
- (e) Removing the second normalisation changes ≤ 6e-16 (not documented, see S2).
- (f) `_check_supported` rejects exactly the options without an implementation (masked attention, swapped attention, non-sinusoidal PE). `deep_supervision` and `extended_non_zero_init` have no effect at inference, so accepting them is correct.
- (g) `pvcnn/src` is byte-identical to upstream `functional/src` incl. the local `TORCH_EXTENSION_NAME` patch.
- (h) state_dict keys = checkpoint keys for robust, unsup_robust and base; `weights_only=True` strict load works.
- Rewiring:
  - No `superflex.*` import or `superflex/` path left in `dsqvla/` (only a docstring citation in `deformable_sq.py:10`).
  - `DEFAULT_CHECKPOINT` resolves to `<repo>/models/superflex/robust`, and `repo_path('')` stays `''`, so the default applies.
  - The config key `superquadrics.checkpoint_dir` and the `--checkpoint-dir` flag are unchanged.
  - Test edits are minimal and sensible.
- Lazy extension: not compiled at import; CPU forward fails fast with a clear message; the build output is in the torch cache, not the source tree.
- Retired front-ends match their git sources (AST). The FastSAM segmenter's logic equals the old hand copy and the live functions with the live config values. The geometric segmenter's switch to the live `fit_table` is equivalent (metrics bit-identical vs Nov 3).
- Evidence numbers I spot-checked all match their files: fixture sha256, noise table, W3.5 FAIL/PASS figures, speeds, W3.7 relative differences.
- Not verified: the vendored `LICENSE` against GitHub; the PVCNN licence text; that `base` = upstream's `superdec` download; fastsam-s (weights missing); the live D435 start (logs show no errors, and the build path is confirmed from the cache).
