# Metrics Explanation for Superquadrics Generator Module

This document introduces the metrics selected to test the segmentation and point clouds generator module and shows the results obtained for each model/method used as basis.

Tests where done using the [`eval_segmentation.py`](../../scripts/eval_segmentation.py) script, which evaluated models/methods on GraspNet-1B (RealSense D435, validation scenes 90-99, resampled to 640x480) and generated three CSV files.

| File | Rows | Columns |
| :--- | :--- | :--- |
| `segmentation_frames.csv` | One per model × scene × view | Every metric for that frame (use it for paired tests, e.g. Wilcoxon) |
| `segmentation_summary.csv` | One per model | Every metric: mean, `_std` and bootstrap 95% CI (`_ci_lo`, `_ci_hi`; 1000 resamples over frames) |
| `segmentation_summary_core.csv` | One per model | Core metrics only (listed below): mean and `_std` |

> ***Evaluated models**: Depth + RANSAC (Geometric method), U²-Net, U²-NetP, FastSAM-s and FastSAM-x. If a node changes, its copy in the script must be updated too.

## 1. Foreground vs. background (`fg_*`)

> **Notation**: $\hat M$ predicted mask, $M$ ground-truth mask, $\lvert\cdot\rvert$ number of pixels/points. ↑ higher is better, ↓ lower is better.

 Instances are ignored: anything that is not background counts as object ($\hat M = \text{labels}>0$, $M = \text{gt}>0$). Answers *does the method separate objects from the table?*

| Metric | Column | Formula | Direction | Description |
| :---:  | :---: | :---: | :---: | :--- |
| **IoU** | `fg_iou` | $\dfrac{\lvert\hat M\cap M\rvert}{\lvert\hat M\cup M\rvert}$ | ↑ | Jaccard index, $\mathcal{J}$ in DAVIS (Perazzi et al., CVPR 2016). Penalises false positives and false negatives together. |
| **MAE** | `fg_mae` | $\dfrac{1}{HW}\sum_{u,v}\lvert\hat M - M\rvert$ | ↓ | Mean absolute error; for binary masks it is the fraction of misclassified pixels (1 − accuracy). Depends on how much of the image the objects cover, so read it together with IoU. 
## 2. Instance segmentation (`inst_*`)

Follows the *Unseen Object Instance Segmentation* protocol (UOIS-Net, Xie et al., T-RO 2021; UCN, Xiang et al., CoRL 2020), the usual one on OCID/OSD. Answers *does the method separate one object from another?*

**Matching.** With the intersection matrix $I_{ij}=\lvert\hat M_i\cap M_j\rvert$, the pairwise F-measure is $F_{ij}=\dfrac{2I_{ij}}{\lvert\hat M_i\rvert+\lvert M_j\rvert}$. The Hungarian algorithm (`linear_sum_assignment`, maximising) finds the one-to-one assignment with the highest total F; pairs with $F=0$ are dropped. The same matching is used for the point-cloud metrics.

| Metric | Column | Formula | Direction | Description |
| :---: | :---: | :---: | :---: | :--- |
| **Overlap F** | `inst_overlap_f` | $\dfrac{2PR}{P+R}$, with $P=\dfrac{\sum_{\text{match}} I_{ij}}{\sum_i\lvert\hat M_i\rvert}$, $R=\dfrac{\sum_{\text{match}} I_{ij}}{\sum_j\lvert M_j\rvert}$ | ↑ | **Main UOIS metric.** Unlike `fg_iou`, it penalises merging two objects into one, because half of the merged blob has no match. |
| **%F ≥ 0.75** | `inst_f075` | $\dfrac{1}{G}\,\text{\#}\{j : F_{ij}\ge 0.75\}$ over matched pairs ($G$ = number of GT objects) | ↑ | Fraction of objects segmented well enough to be usable. The most interpretable one for manipulation ("the robot can use 55% of the objects"). |

## 3. Point-cloud quality (`pc_*`)

Evaluates what the selected superquadric backend consumes: the points of `cloud_labels` (for the geometric method it can differ from the 2D mask).

**Reference cloud.** Sensor depth under the GT mask eroded 2 px, inside [`--min-depth`, `--max-depth`]. The erosion keeps the reference free of edge *flying pixels*. It is the observed surface, not the CAD mesh, so these metrics measure segmentation rather than sensor noise. The `oracle` model gives the floor of the reference: ~1% outliers.

For each matched pair, $\hat X$ is the predicted cloud, $X$ the reference, $d(\cdot,\cdot)$ the nearest-neighbour distance (`cKDTree`) and $\tau$ = `--dist-tol`. Values are averaged over the matched objects of the frame; missed objects are already penalised in section 2.

| Metric | Column | Formula | Direction | Description |
| :---: | :---: | :---: | :---: | :--- |
| **Outlier ratio** | `pc_outlier_ratio` | $\dfrac{1}{\lvert\hat X\rvert}\text{\#}\{x\in\hat X : d(x,X)>\tau\}$ | ↓ | Geometric contamination (flying pixels, tails, curtains, table points). Key metric: `normalize_points` uses $2\max\lvert p\rvert$, so **a single distant outlier shrinks the whole cloud**. |
| **Completeness** | `pc_completeness` | $\dfrac{1}{\lvert X\rvert} \text{\#}\{y\in X : d(y,\hat X)\le\tau\}$ | ↑ | Fraction of the real visible surface that was covered. Low values mean a cropped object (e.g. `plane_clearance` cutting its base), so SuperFlex gets an incomplete shape. |

---

## 4. Efficiency

| Metric | Column | Formula | Direction | Description |
| :---: | :---: | :---: | :---: | :--- |
| **Parameters** | `params_m` | Trainable parameters [M] | ↓ | 0 for the geometric method. |
| **Peak VRAM** | `vram_peak_mb` | `max_memory_allocated` − memory in use before loading the model [MB] | ↓ | Weights + activations. Matters because the GPU is shared with SuperFlex and the VLA. |
| **Throughput** | `fps` | $1000/\overline{\text{latency}}$ | ↑ | Sustained throughput. Latency is the wall time of one segmenter call (RANSAC + network + morphology + labelling), wrapped in `torch.cuda.synchronize()`, `--warmup` frames excluded. Excludes PNG reading and ROS transport. |
| **Latency p95** | `latency_p95_ms` | 95th percentile of the latency [ms] | ↓ | For real-time control the p95 matters, not the mean: occasional spikes are what drop frames. |

## 5. Superquadric quality

Answers *does the segmentation produce better superquadrics?* The  predicted clouds of the matched objects (≥ 32 points) go through the SuperFlex runner with denoise + complete + canonical + uniform and the **plane estimated by the method itself**. SuperFlex uses active deformed primitives from its `robust` checkpoint.

The unified protocol combines the paper's surface/occupancy metrics with the existing radial/flatness diagnostics; it is **not a weighted composite score**. Let $X$ be the visible reference, $S$ the sampled predicted surface, $d$ the Euclidean nearest-neighbour distance, and $s=2\max\lvert X-X.\mathrm{mean}(0)\rvert$ in metres. Precision $P$ measures sampled prediction points within $0.01s$ of $X$; recall $R$ measures reference points within $0.01s$ of $S$ (inclusive threshold).

**Solina-Bajcsy radial distance.** For a superquadric with semi-axes $(a_1,a_2,a_3)$, profile exponent $\varepsilon_1$ (`e_prof`) and section exponent $\varepsilon_2$ (`e_sect`), a point $x$ in the primitive's local frame gives the inside-outside function

$$F(x)=\left[\left(\frac{x}{a_1}\right)^{2/\varepsilon_2}+\left(\frac{y}{a_2}\right)^{2/\varepsilon_2}\right]^{\varepsilon_2/\varepsilon_1}+\left(\frac{z}{a_3}\right)^{2/\varepsilon_1}$$

($F<1$ inside, $F=1$ on the surface, $F>1$ outside). The radial distance approximates the Euclidean distance to the surface along the ray from the primitive centre, and each point is assigned to its closest primitive:

$$d_r(x)=\lVert x\rVert\,\left|F(x)^{-\varepsilon_1/2}-1\right|,\qquad E(X)=\frac{1}{\lvert X\rvert}\sum_{x\in X}\min_k d_r^{(k)}(x)$$

It is evaluated in log space (`logaddexp`) because the $2/\varepsilon$ exponents reach 20 and overflow to NaN otherwise. 

**Parametric Deformations**: SuperFlex extends the expressiveness of these representations by introducing two types of global shape deformations, resulting in eight additional parameters: 
- *tapering*: narrowing and widening a shape along a specific axis in two directions $(\tau_x,\tau_y)$.
- *bending*: warp a straight line into a circular arc with curvature $k$ by deforming it along a specific axis with an angle $\alpha$.

Bending, then tapering, are applied in that order before evaluating the radial diagnostic.


| Metric | Column | Formula | Direction | Description |
| :---: | :---: | :---: | :---: | :--- |
| **Chamfer-L1** | `sf_chamfer_l1_mm` | $\frac12[\mathrm{mean}_{x\in X}d(x,S)+\mathrm{mean}_{y\in S}d(y,X)]$ [mm] | ↓ | Bidirectional Euclidean surface distance; normalized output divides by $s$. |
| **Chamfer-L2** | `sf_chamfer_l2_mm2` | $\frac12[\mathrm{mean}_{x\in X}d(x,S)^2+\mathrm{mean}_{y\in S}d(y,X)^2]$ [mm²] | ↓ | Squared distance, **not** RMS or mm; normalized output divides by $s^2$. |
| **Surface F-score** | `sf_f_score_1pct` | $2PR/(P+R)$; 0 if both vanish | ↑ | Fidelity at 1% reference scale. F/P/R are in [0, 1]; full summaries also report precision and recall.  |
| **Active primitives** | `sf_n_sq` | $K$ | Context | Compactness; fewer primitives is useful only at comparable fidelity. |
| **Radial error (reference cloud)** | `sf_radial_gt_mm` | $E(X)$ [mm], primitives fitted on $\hat X$ | ↓ | Legacy task diagnostic: table leakage and cropped objects can worsen it. Deformation-aware for SuperFlex; not Euclidean Chamfer. |
| **Flatness** | `sf_flatness` | $\dfrac{1}{K}\sum_{k=1}^{K}\dfrac{\min(a_1^{(k)},a_2^{(k)},a_3^{(k)})}{\max(a_1^{(k)},a_2^{(k)},a_3^{(k)})}$ | Context | Base semi-axis ratio. Historical rigid heuristics: < 0.15 slab-like, > 0.35 less flat. For deformed primitives it is not a volume measure; do not maximise blindly. |

## 6. Run the evaluation script

**Recommendation.** SuperFlex `robust` is the recommended baseline for the next experiments because it supports tapering/bending and partial-cloud inference. Its accuracy relative to SuperDec + merge still needs a full comparison. The node and offline tool keep `superflex` as their default; segmentation evaluation enables SQ scoring only when requested.

**Paper correspondence.** [`refs/superflex.pdf`](../../refs/superflex.pdf), §5.1 “Metrics” (p. 9) and Table 1 (p. 10), reports IoU, F-score, Chamfer-L1/L2, #primitives and runtime; it identifies occupancy IoU as the primary reconstruction metric. Table 1 uses **normalized Chamfer ×100**, not mm/mm². Upstream `superflex/superflex/utils/evaluation.py` uses F-score at 0.01 normalized units. Our visible-depth scores below are not the paper's full-shape benchmark.

Run from the repository root; use a **new output directory**, not the historical CSV directory:

```bash
.venv/bin/python scripts/eval_segmentation.py \
  --models oracle --superflex --scenes 90 --max-frames 2 --sq-every 1 \
  --checkpoint-dir '' --sq-samples 4096 --sq-resolution 40 --sq-warmup 2 \
  --out runs/sf-quality-pilot
```

No ROS is needed. An empty `--checkpoint-dir` selects `models/superflex/robust`. For full experiments, select all intended models/scenes and remove `--max-frames 2`; the example is only a smoke check.

**Front-ends (since 2026-12-07).** `fastsam-s` and `fastsam-x` run the live `dsqvla` segmentation functions (`fit_table` → `segment_on_table` → `paint_labels` → `clean_labels`), with the prompt stage skipped so every mask standing on the table is kept, and with the settings of `dsqvla/inference_utils/config.yaml`, instead of a hand-written copy. `geometric`, `u2net-v2` and `u2netp-v1` come from the retired ROS nodes; their code is kept in [`scripts/retired_frontends/`](../../scripts/retired_frontends/), and their table step is the same `fit_table`. On the first 8 frames of scene 90 this version reproduces the 2026-11-03 per-frame segmentation, point-cloud and plane metrics exactly (difference 0) for `geometric`, `u2net-v2`, `u2netp-v1` and `fastsam-x`. SuperFlex metrics depend on the order models share the runner's random preprocessing; where that order matches, they agree to within 0.5 % (GPU noise).

## Results

**Completed run (best values in bold):** GraspNet-1Billion RealSense scenes 90–99, stride 8, 640×480, **320 frames per method / 1,600 total**. SuperFlex was scheduled every fourth frame (80 per method): **399 scored frame-batches and 2,281 matched object evaluations**. The unified quality table combines paper metrics and radial/flatness diagnostics from the **same run**. Each quality value is first averaged over eligible matched objects in a frame, then reported as mean ± sample std over scored frames.

**Provenance.** GPU: NVIDIA GeForce RTX 4080 Laptop GPU; Python 3.12.3; Torch 2.14.0+cu130 / CUDA 13.0. SuperFlex checkpoint: `superflex/checkpoints/robust/ckpt.pt`. Inference uses canonical + denoise + complete + uniform. Surface sampling: seed 0, 4096 samples, resolution 40; warmup: 5 segmenter calls and 2 SQ calls per method.

| Superquadric metric | Geometric | U²-Net | U²-NetP | FastSAM-s | FastSAM-x |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Chamfer-L1 [mm] ↓ | 26.461 ± 23.658 | 18.336 ± 9.748 | 18.913 ± 8.725 | 11.539 ± 3.142 | **10.343 ± 1.957** |
| Chamfer-L2 [mm²] ↓ | 3732.230 ± 7011.940 | 1199.560 ± 1304.690 | 1225.700 ± 1123.120 | 435.503 ± 298.793 | **324.181 ± 277.768** |
| Surface F-score @ 1% ↑ | 0.0632 ± 0.0370 | 0.0779 ± 0.0568 | 0.0802 ± 0.0466 | 0.0996 ± 0.0313 | **0.1009 ± 0.0322** |
| Active primitives | 4.914 ± 1.290 | 4.927 ± 1.420 | 4.967 ± 1.338 | 4.054 ± 0.840 | 4.181 ± 0.820 |
| Radial error [mm] ↓ | 9.278 ± 7.967 | 10.296 ± 6.996 | 10.691 ± 8.018 | 11.000 ± 5.380 | **8.573 ± 3.062** |
| Flatness | 0.414 ± 0.079 | 0.386 ± 0.084 | 0.386 ± 0.075 | 0.363 ± 0.050 | 0.374 ± 0.047 |
| Scored frames | 80 | 80 | 79 | 80 | 80 |
| Evaluated objects | 350 | 278 | 291 | 658 | 704 |

| Segmentation / cloud / cost metric | Geometric | U²-Net | U²-NetP | FastSAM-s | FastSAM-x |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Parameters [M] | 0.00 | 44.01 | 1.13 | 11.79 | 72.23 |
| Peak VRAM, SQ active [MB] | 204.3 | 376.9 | 200.8 | 298.3 | 534.1 |
| Segmenter FPS | 24.3 | 35.1 | 36.7 | 44.4 | 22.1 |
| Segmenter latency p95 [ms] | 49.7 | 35.8 | 32.0 | 26.5 | 49.1 |
| Foreground IoU ↑ | 0.649 ± 0.076 | 0.490 ± 0.229 | 0.585 ± 0.207 | 0.617 ± 0.127 | 0.714 ± 0.100 |
| Foreground MAE ↓ | 0.144 ± 0.042 | 0.166 ± 0.077 | 0.136 ± 0.072 | 0.124 ± 0.047 | 0.096 ± 0.038 |
| Instance overlap F ↑ | 0.422 ± 0.175 | 0.393 ± 0.170 | 0.429 ± 0.178 | 0.663 ± 0.107 | 0.689 ± 0.087 |
| Instances F ≥ 0.75 ↑ | 0.247 ± 0.185 | 0.175 ± 0.134 | 0.180 ± 0.162 | 0.570 ± 0.152 | 0.615 ± 0.157 |
| Cloud outlier ratio ↓ | 0.290 ± 0.202 | 0.220 ± 0.201 | 0.240 ± 0.197 | 0.035 ± 0.045 | 0.022 ± 0.032 |
| Cloud completeness ↑ | 0.908 ± 0.085 | 0.838 ± 0.143 | 0.838 ± 0.150 | 0.810 ± 0.082 | 0.842 ± 0.066 |

>**Note:.** *U²-Net was trained on GraspNet scenes 0-89, and scenes 90-99 may have been used to select `best.pth`, which would give it a slight bias. U²-Net does not apply `reject_flying_pixels`, so its 3D metrics also reflect that design choice. The temporal stability of the masks is not measured, because the GraspNet camera moves between views.

To reproduce all five methods from the repository root (no ROS needed; `models/FastSAM-s.pt` must be present):

```bash
.venv/bin/python scripts/eval_segmentation.py \
  --models geometric,u2net-v2,u2netp-v1,fastsam-s,fastsam-x --superflex \
  --scenes 90-99 --stride 8 --size 640x480 --device cuda \
  --sq-every 4 --sq-samples 4096 --sq-resolution 40 --sq-warmup 2 \
  --warmup 5 --out runs/sf-quality-full
```

The 2026-11-03 run itself was made in two parts: `geometric`, then `u2net-v2,u2netp-v1,fastsam-s,fastsam-x`, after the first run stopped at U²-Net. Each part started a new SuperFlex runner, which `sf_*` values depend on (see above). The exact code of that run is in git before commit `0e14f06`, with the U²-Net model from `7910c47^`.