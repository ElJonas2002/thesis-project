# Thesis project logbook — 3D perception for VLA-driven robotic manipulation

> **Last update**: 2026-12-14

## 1. Project goal

Build a perception module that lets a VLA policy driving a **Franka Emika** arm **understand a tabletop scene and grasp the objects in it**. The robot must answer three questions:

1. **What is on the table?** → separate the objects from the background.
2. **What shape does each object have?** → describe it compactly enough for a planner to reason about.
3. **How do I grasp it / avoid it?** → motion and grasp planning.

### The representation problem

A depth camera returns a **point cloud**: hundreds of thousands of loose $(x, y, z)$ coordinates. That is too raw:

- Heavy (~300,000 points per frame).
- Says nothing about the *shape* of the object.
- Collision checking against 300,000 points makes a trajectory planner very slow.

This thesis uses **superquadrics**: parametric shapes that cover boxes, spheres, cylinders, ellipsoids and every smooth transition between them with **11 parameters**:

| Property | #Params | Meaning |
|---|---|---|
| `scale` | 3 | semi-axes along $x,y,z$ |
| `shape` (exponents) | 2 | how "boxy" or "round" the profile ($\epsilon_1$) and the cross-section ($\epsilon_2$) are |
| `rotation` | 3 (4 as quaternion) | orientation |
| `translation` | 3 | centre position |

A complex object becomes a handful of superquadrics: **300,000 points → ~50 numbers**, with closed-form inside-outside tests for collisions and grasp candidates. 

These primitives, also also known as *rigid superquadrics*, have a serious limitation in the expressiveness of a complex object, because they can only represent an object using rigid figures like cubes, ellipsoids or spheres, which lack of adaptability for most shapes of the daily-life objects we can find. That's the reason why an extended group of superquadrics, known as *deformable superquadrics*, were chosen to represent a large variety of objects on a scene. The network used for this conversion is [**SuperFlex**](https://superflex3d.github.io/), a pretrained Transformer that takes a full cloud of $N$ points $(x,y,z)$ sampled from a closed *shell* and returns:
1. a $P \times 20$ matrix with the 19 parameters plus an existence probability $\alpha$ for each predicted superquadric;
2. an $N\times P$ point-to-primitive assignment matrix.

The other 8 parameters are obtained by applying two types of shape deformations to a single rigid primitive:
- *tapering*: narrowing and widening the shape along a specific axis in the two other directions. Fedele, et. al. highlight that tapering the shape along $z$ axis on $x$- and $y$-directions is enough for an accurate representation. This leads to a **single pair parameters** $(\tau_x, \tau_y)$.
- *bending*: curving a straight line to create an arc with curvature $k$. This is achieved by curving the line by $\alpha$ degrees along a specific axis. This process is required for the three spatial axes, resulting in **three pairs of parameters** $(k_x,\alpha_x)$, $(k_y,\alpha_y)$ and $(k_z,\alpha_z)$.

### Scope of this document

The path from *"open the camera"* to *"publish one set of superquadrics per object, in the camera frame, inside Isaac Sim"*.

---

## 2. Progress

### 2.1 Segmentation: from geometry to a hybrid pipeline

#### Step 1 — Geometric background removal (depth + RANSAC)

> *"Keep whatever lies at a reasonable depth AND above the table."*

All the geometric operations live in `bgrem_utils.py` (ROS package, removed) and are shared by every segmentation node.

***I*: Colour/depth synchronisation.** Colour and aligned depth arrive on separate topics; `ApproximateTimeSynchronizer` pairs them within 50 ms (100 ms in `fastsam_node`, whose inference is slower).

***II*: Precomputed rays.** Back-projection needs the intrinsics $(f_x, f_y, c_x, c_y)$:

$$X = \frac{u - c_x}{f_x} \cdot Z, \qquad Y = \frac{v - c_y}{f_y} \cdot Z$$

The $\frac{p - c}{f}$ term never changes, so it is stored once as an `(H, W, 2)` ray table and the `camera_info` subscription is destroyed.

***III*: Depth decoding.** Images are decoded straight from the message buffer (`image_to_array`, no `cv_bridge`) and the depth map goes through a 5×5 median blur before conversion to metres.

***IV*: Pass-through.** $d_{min} < d < d_{max}$ (0.20–1.20 m) removes the far background and zero-depth holes.

***V*: Vectorised RANSAC.** 128 plane hypotheses $n_x x + n_y y + n_z z + d = 0$ are scored at once on 4000 sampled points with one matrix product:

```python
inlier_counts = (np.abs(points @ normals.T + offsets) < threshold).sum(axis=0)
```

The `(4000, 128)` distance matrix replaces a Python loop. It works because **the table is the largest surface in the scene**.

***VI*: SVD refinement.** The winning plane is refit on all its inliers; the last right-singular vector is the direction of least spread, i.e. the normal. The normal is then flipped so that $d > 0$ (oriented towards the camera). `freeze_plane` reuses the first valid plane when the camera is static.

***VII*: Mask.** A point is an object if its signed distance to the plane exceeds `plane_clearance` (1 cm):

```python
above[in_volume] = (points @ normal + offset) > self.plane_clearance
```

#### Step 2 — Instance labelling

`cv.connectedComponentsWithStats` labels the blobs and drops those under `min_blob_area` (300 px). The cloud is published as a `PointCloud2` with a fourth `instance` field (`[x, y, z, instance]`, 16 bytes/point), serialised with `tobytes()`.

#### Step 3 — Flying-pixel rejection

**Problem:** stereo matching interpolates across depth discontinuities, producing "curtains" of points hanging between object and background.

**Why it matters:** SuperFlex normalises with `scale = 2 * max|p|`, so **a single outlier 10 cm away shrinks the whole cloud** to ~30% of its size.

**Solution:** a morphological gradient (max − min over a 3×3 window) with a **depth-dependent budget**, because D435 stereo error grows with $z^2$:

```python
high = cv.dilate(np.where(in_volume, depth, 0.0), kernel)
low = cv.erode(np.where(in_volume, depth, 2.0 * max_depth), kernel)
budget = edge_threshold * (depth / edge_reference) ** 2
return in_volume & ((high - low) < budget)
```

- Invalid pixels are pushed to the opposite extreme in each operation, so sensor holes do not read as depth jumps.
- With $\tau = 1$ mm at $z_{ref} = 0.1$ m, the budget is 25 mm at 0.5 m. A fixed millimetre threshold was either too strict far away or too lenient up close.

#### Step 4 — Colour-guided mask refinement (Geometric method only)

Aligned depth is interpolated, so the geometric mask cuts 1–2 px inside the real outline. A hand-written **colour guided filter** (He et al., TPAMI 2013; `cv.ximgproc` is not in this OpenCV build) snaps the mask to the colour edges. Only pixels that are **also geometrically raised** become 3D points, so the refined mask can never leak table points into the cloud.

#### Step 5 — Learned segmentation: U²-Net

The geometric method cannot split **touching objects** (one blob). U²-Net was trained on DUTS-TR and fine-tuned for *objectness* on GraspNet-1Billion (details in [U2NET_SESION.md](U2NET_SESION.md)): IoU 0.911, 99.3% of objects recovered. However, it outputs a **single** saliency mask, so instances are still split by connected components and the touching-objects problem remains. Node kept as `u2net_bgrm.py` for benchmarking only.

#### Step 6 — Hybrid segmentation: FastSAM + table geometry (adopted)

`fastsam_node` (`fastsam_bgrem.py` (ROS package, removed)) combines a class-agnostic instance segmenter with the RANSAC table:

1. **FastSAM** (YOLOv8-seg backbone, "segment everything") produces candidate masks.
2. **Geometric filter**: a mask is kept only if
   - its area is < 30% of the image (`max_mask_ratio`; larger ones are table/background),
   - it has ≥ `min_blob_area` raised pixels,
   - more than 50% of its valid depth is above the table (`min_above_ratio`).
3. **Optional text prompt** (CLIP ranking) applied *after* the filter, so CLIP only ranks plausible objects. Comma-separated terms; changeable at runtime via `ros2 run intel_realsese prompt_cli`
4. **Overlap resolution**: masks are painted largest first so nested (smaller) masks win; labels are intersected with the raised pixels and slivers < `min_blob_area` are dropped.

#### Step 7 — Segmentation benchmark

The script [eval_segmentation.py](../../../scripts/eval_segmentation.py) evaluates every method on GraspNet-1Billion (RealSense, scenes 90–99, 320 frames, 640×480) with UOIS metrics, point-cloud and superquadrics quality. Definitions and results can be found in `SQ_METRICS.md` (removed).

### 2.2 Shape abstraction: SuperDec

#### Step 8 — Offline validation and preprocessing

`superdec_offline.py` (removed) runs the `normalized` checkpoint on the clouds captured by the `~/snapshot` service of `fastsam_node` (which writes `snapshots/<timestamp>/objNN.ply` plus `plane.npz`). All preprocessing now lives in `superdec_utils.py` (removed), so the bench and the ROS node run **the same code path**. On a headless server `--export` writes the fitted meshes and the segmented clouds as PLY pairs to open elsewhere.

| Switch | What it does | Why |
|---|---|---|
| `--denoise` | Statistical outlier removal (20 neighbours, 2σ) | One outlier corrupts the normalisation |
| `--canonical` | Rotates the table normal to $+Y$ | Matches ShapeNet's y-up prior |
| `--complete` | Closes the single-view shell with the table as floor | SuperDec was trained on closed mesh surfaces |
| `--uniform` | Voxel downsample with binary-searched voxel size (~1.3 × 4096 points) | Equalises density between real and synthetic surfaces |
| `--merge` | Closed-form primitive merging (Step 10) | Removes stacked/redundant primitives (not applied by SuperFlex) |
| `--lm` | LM refinement after the merge (Step 10b), `--lm-steps` iterations | Polishes the merged fits (not applied by SuperFlex) |

**Metric correction.** "Fewer primitives = better" proved a **defective proxy**: visual inspection in viser showed flat slabs glued to the visible face. It was replaced by:

$$\text{flatness} = \text{mean}\left(\frac{\text{min edge}}{\text{max edge}}\right)$$

and, finally, by the **Solina-Bajcsy radial distance** from the cloud to the closest primitive, which is the honest quality measure used everywhere now.

**`--complete` (closed shell).** On a 64×64 height map over the plane: a floor point per occupied cell (30% of the input count) and walls along the silhouette border (60%), with **continuous** random heights and in-cell jitter. The first version used 12 fixed wall heights and produced ziggurat-like stacks, one slab per ring.

**Results on the real 3-object scene (radial error):**

| Configuration | obj01 (aluminium profile) | obj02 (cube) | obj03 (cylinder) |
|---|---|---|---|
| `--canonical --denoise` | 8.66 mm | 5.83 mm | 5.84 mm |
| **`+ --complete --uniform`** | **7.05 mm** | **2.82 mm** | **2.42 mm** |

`--lm` (SuperDec's Levenberg-Marquardt refinement) gave no measurable gain (flatness 0.401 → 0.404) and is not used; it was later found to run before the merge and be discarded (see Step 10b).

#### Step 9 — Box bias refinement

**Finding.** SuperDec assigns the same cross-section exponent to a cube (`eps_sect` 0.288) and a cylinder (0.294). Its training categories (table, car, chair, airplane, sofa, …) are dominated by flat faces and contain no cylindrical containers: a **domain gap**.

**Decisive experiment.** Fitting a **single** superquadric to the raw cloud, initialised with PCA:

| Object | `eps_prof` | `eps_sect` | Reading |
|---|---|---|---|
| obj02 (cube) | 0.413 | **0.220** | box ✓ |
| obj03 (cylinder) | 0.125 | **0.882** | round section ✓ |

#### Step 10 — Closed-form primitive merging

**Key observation**: *9 of the 11 parameters have a closed-form estimate*. For a group of points, the centroid gives the translation, the PCA eigenvectors give the rotation and the per-axis maximum gives the extents. Only the two exponents and a global shrink factor need searching.

`fit_groups` evaluates, for all groups in one batched kernel:
- 3 shrink factors × 5 × 5 exponent pairs in $[0.1, 1.9]$,
- × 3 axis permutations, because a squat cylinder has two near-equal radial variances and `eigh` may put the symmetry axis inside the cross-section, where a box *is* the better fit.

`merge_object` then runs a greedy search over SuperDec's point-to-primitive assignment (kept as is, since that part the network does well):

```python
ratio = cand / max(residual[a], residual[b])   # relative: object size cancels out
if ratio.min() > tol: break                     # tol = 1.15
```

Each round fits **all pairs in one call** and accepts only the best merge. The surviving groups are refit on a finer 13×13 grid with up to 768 points each. *(Criterion and refit of all groups retired in Step 10c; only merged groups are refitted now.)*

| | Retired Adam refinement | Closed-form merge |
|---|---|---|
| Cost per candidate | 300 Adam iterations × 3 seeds | 1 `eigh` + grid lookup |
| Parallelism | Python loop | one kernel per round |
| Time (3 objects) | 56 s | **0.13 s** |

**Adopted configuration** (defaults of `SuperDecRunner` and of the launch file):

```bash
python scripts/superdec_offline.py --canonical --denoise --complete --uniform --merge --viser --export exports/run01
```

#### Step 10b — LM refinement after the merge (optional, off by default)

The `--lm` result in Step 8 was misleading: LM ran *inside* the network forward, **before** the merge, and `merge_stage` keeps only `assign_matrix`/`exist`, so its output was discarded. `lm_stage` now runs SuperDec's `LMOptimizer` **after** the merge, seeded with the merged primitives and their hard assignment:

- Exponents are clamped to $[0.101, 1.899]$ first: the merge grid emits exactly 0.1/1.9, which LM's `logit((\varepsilon-0.1)/1.8)` maps to $\pm\infty$.
- **Guard:** a primitive keeps the LM result only if it is finite and lowers the radial error on its own points, so LM can never worsen a fit.
- **CUDA only (`LMOptimizer` hard-codes `.cuda()`)**: on CPU it is disabled with a warning.
- **Upstream quirk**: LM's coverage term zeroes the distance of assigned points, so it is ~constant and LM effectively minimises only the weighted radial residual.

Measured on snapshot `20261015_111823` (`--canonical --denoise --complete --uniform --merge`):

| Radial error | obj01 | obj02 | obj03 | Extra time (3 objects, warm) |
|---|---|---|---|---|
| Merge only | 4.14 mm | 7.49 mm | 1.70 mm | — |
| `+ --lm` (5 steps) | 3.83 mm | 7.23 mm | 1.51 mm | ~0.3 s |
| `+ --lm --lm-steps 10` | 3.76 mm | 7.18 mm | 1.47 mm | ~0.45 s |

LM was accepted on every primitive. It mainly corrects extents, centre and orientation; the exponents barely move, so it does **not** fix the box bias of Step 9.

#### Step 10c — Merge redesign

**Problem.** Without merge, the network's primitives reproduce the object (e.g. the cube) but are too many; with the Step 10 merge there are fewer primitives, but they deform into rounded blobs.

**Diagnosed causes in the Step 10 merge:**

1. `merge_stage` refitted **all** groups in closed form, discarding the network's parameters even for groups that were never merged.
2. Rotation came only from PCA, which is arbitrary for isotropic shapes. On a synthetic cube (half-side 0.4) the fit was rotated, inflated and rounded: scale 0.51–0.64, $\varepsilon$ 1.3–1.75, radial error ~0.052 vs. 0.0023 for the true parameters.
3. Centre = point mean and extent = max, both biased by uneven depth-camera density and outliers.
4. `ratio = cand / max(residual[a], residual[b])` with `residual[a] = cand` after each merge compounded the tolerance (~$1.15^k$); there was no adjacency check.
5. Merge subsampling used the runner's shared `rng`, so it was not reproducible.

**New design** (`fit_groups`, `merge_object`, `merge_stage`, `table_up`):

- **Unmerged groups keep the network's parameters exactly.** Only merged groups are refitted (grid $2\cdot\text{grid}+3$, up to $4\cdot\text{cap}$ points).
- **No dropped points.** Points of primitives with < 32 points or switched off are given to the nearest surviving leaf (the old merge left 0.7–1.3 % of points unassigned; now 0 %).
- **Rotation candidates** in `fit_groups`, each tried in 3 cyclic axis permutations: PCA; a minimum-area footprint rectangle around the table normal `up` ($+Y$ after the canonical rotation, from `table_up`); and seed rotations (network rotations of the 2 largest leaves). Axes are estimated on "core" points (the `trim` fraction farthest from the median is dropped).
- **Centre and extents** from the per-axis `trim` / `1 − trim` quantiles (bounding-box midpoint) instead of mean/max.
- **Merge criterion.** A union is accepted only if **both** errors stay $\le$ `tol` × the baseline of its leaves' primitives *together* (each leaf represented by the better of its network primitive and its own closed-form fit):
  - *Fit*: mean radial distance of the union points. Baseline: each point to the closest leaf primitive (neighbouring primitives overlap and cover each other's points, so a leaf vs. only its own primitive understates what a merge loses).
  - *Coverage*: area-weighted mean distance from surface samples to the nearest point of the whole object. The baseline ignores samples buried inside another leaf of the union. Area weighting matters: an angular $(\eta, \omega)$ grid puts nearly all samples on edges/corners when $\varepsilon \approx 0.1$, which penalised sharp boxes.
  - The baseline depends only on the leaves, so the tolerance no longer compounds. Baselines are floored at `MERGE_FLOOR` = 5e-3 (normalised units; ~0.5–1.25 mm on 0.1–0.25 m objects).
  - Only pairs whose closest points lie within `adjacency` (normalised units) are tested.
- **Deterministic merge.** Each call uses a fresh `np.random.default_rng(seed)`, so the same network output always merges identically (verified). The SuperDec forward itself is **not** deterministic on CUDA (two forwards on the same input differ, verified), so frame-to-frame variation remains upstream.

**Parameters** (ROS param / launch arg / `SuperDecRunner` kwarg; bench flag in brackets). The user approved the new parameters and the new default:

| Parameter | Default | Meaning |
|---|---|---|
| `merge_tol` [`--merge-tol`] | **1.3** (was 1.15) | Max ratio vs. the leaf ensemble, on fit **and** coverage (meaning changed) |
| `merge_trim` [`--merge-trim`] | 0.01 | Quantile trimmed for axes, centre and extents of a merged primitive |
| `merge_adjacency` [`--merge-adjacency`] | 0.05 | Max gap between primitives that may merge (normalised units) |

**Tests.** 24 pytest tests in `test_superdec_merge.py` (removed) (CPU synthetic + 1 CUDA LM test): cube on table / free pose with seed, cylinder, uneven density + outliers, cube split in 2/4 (with/without noise) merges back, separate objects never merge, L-shape stays 2, curved chain does not collapse, unmerged groups keep network parameters exactly, orphan points reassigned, fallback when all groups are tiny, batch padding, determinism, area-weighted samples, `lm_stage` after merge. Plugin autoload must be disabled (the ROS `launch_testing` plugin needs `lark`, absent in the venv):

```bash
cd src/intel_realsense && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../../.venv/bin/python -m pytest test/test_superdec_merge.py
```

**Protocol.** 4 captures of the **same** scene (`snapshots/20261022_*`: obj01 cube, obj02 robotic hand, obj03 hand drill, obj04 bottle), flags `--canonical --denoise --complete --uniform`. `20261022_150557` was used for calibration only; `150609`, `150616`, `150938` are held out. "Old" = the HEAD (Step 10) merge run with the new bench through a temporary worktree.

**Calibration** (`150557`, final design): `tol` 1.15 → cube stays at 2 primitives; **1.3** → cube becomes 1 box, other objects unchanged (cube recon 2.79 vs. 2.46 mm without merge); 1.5 → bottle and drill merge badly (bottle +1.6 mm, drill coverage p95 24 mm). `trim` 0 was worse than 0.01; 0.05 merged hand/bottle with +0.6/+0.7 mm.

**Held-out results** (medians over the 3 held-out captures; recon = radial error; all distances in mm):

| Object | Merge | #sq | Recon | Coverage | Coverage p95 | `eps_prof` / `eps_sect` |
|---|---|---|---|---|---|---|
| Cube | off | 4 | 2.69 | 2.75 | 5.99 | 0.16 / 0.28 |
| | old | 1 | 5.27 | 4.49 | 9.20 | 1.05 / 1.45 |
| | **new** | **1** | **2.57** | 2.84 | 7.98 | 0.15 / 0.25 |
| Hand | off | 3 | 5.63 | 4.09 | 10.66 | |
| | old | 1 | 9.22 | 6.19 | 13.56 | |
| | **new** | 3 | 5.63 | 4.09 | 10.32 | (unchanged) |
| Drill | off | 5 | 7.56 | 5.29 | 12.52 | |
| | old | 2 | 9.83 | 6.24 | 16.76 | |
| | **new** | 5 [4–5] | 7.65 | 5.31 | 12.34 | |
| Bottle | off | 3 | 5.03 | 3.82 | 8.30 | |
| | old | 1 | 7.19 | 3.85 | 8.47 | |
| | **new** | 2 | 5.90 | 4.58 | 15.20 | |

- **Acceptance** (plan criterion: recon ≤ off + 0.5 mm): met for cube, hand and drill; **not met for the bottle** (+0.87 mm median; it merges 3 → 2 and coverage p95 nearly doubles).
- **Time:** merge ~0.28–0.33 s (old) vs. ~0.5–0.67 s (new) for 4 objects (bench, RTX 4080 Laptop); the user accepted the increase. Node end-to-end (warm): ~0.4 s for 4 objects, ~0.8 s with `lm:=true`; LM accepted all primitives.
- **Tried and rejected (no gain):** letting a leaf primitive "absorb" a union instead of refitting (bottle merged to 1 at `tol` 1.3, cube worse at 1.15); tail-mean coverage over the worst 20 % of area (bottle unchanged, cube sometimes 2).
- **Limitations:** evidence is preliminary (one scene, 1 calibration + 3 held-out captures, a single run each with a non-deterministic network). `tol` trades parsimony vs. fidelity: the cube's final merge ratios (~1.15–1.3) overlap with the bottle's merges. See Open challenge E.

#### Step 10d — SuperFlex backend

[SuperFlex](https://github.com/GabrielTavernini/superflex) (ECCV 2026, MIT, `refs/superflex.pdf`) uses SuperDec's architecture with a wider output head. Each primitive gets **tapering** $\tau \in [-1, 1]^2$ and **bending** (curvature $k$ and angle $\alpha$ about z, x, y): 19 parameters instead of 11. The checkpoint used is `robust` (fine-tuned on partial clouds), with no test-time optimisation. In the current code, `superflex` is the default backend of `superdec_node` and `sq_launch.py`.

| Stage | Main output |
|---|---|
| Setup | Upstream repo, build patch, checkpoints, GT meshes |
| Deformable SQ maths | `deformable_sq.py` (ROS package, removed) |
| Backend runner | `superflex_utils.py` (ROS package, removed) |
| F3 — Node integration | `backend` parameter, `~/superquadrics` topic |
| Offline bench | `superdec_offline.py --backend superflex` |
| F4 — Shared quality metrics | One Chamfer / F-score scorer for both backends |
| F5 — Progress documentation | Metrics README and presentation updated |
| F6 — Five-segmenter evaluation | SuperFlex scores on GraspNet for all front ends |

**Setup.**

```bash
git clone https://github.com/GabrielTavernini/superflex.git && git -C superflex checkout 15b63b2
git -C superflex apply ../scripts/patches/superflex_pvcnn_build.patch
cd superflex && bash scripts/download_checkpoints.sh   # or only the gdown lines needed
python setup_sampler.py build_ext --inplace && rm -rf build   # only for the parity tests
```

- **Checkpoints:** `superflex/checkpoints/{robust,superflex,unsup_robust,base}`. `base` is rigid, is not fetched by the script and keeps its config under `superdec:`.
- **Build patch** (`superflex_pvcnn_build.patch` (removed)): the same CUDA 13 / g++-13 / C++20 fix as `superdec/`, plus its own extension name (see the main [README](../../../README.md)). Inference needs no extra pip package.
- **Smoke test** (RTX 4080 Laptop, 4096 points, snapshot `20261022_150609`): all five checkpoints give finite outputs. The network forward takes 6.5–9.5 ms (B=1) and 11.3–11.5 ms (B=4), with 146 MiB peak VRAM with all five loaded. SuperDec and SuperFlex can run in the same process. One capture only; not a comparison.
- **Ground-truth meshes:** GraspNet object models from the Hugging Face mirror `DravenALG/GraspNet-1Billion` (`models.tar`, 12.8 GB) in `datasets/GraspNet-1Billion/models/000–087`. With the per-view 6D poses they give full-object ground truth for real RealSense captures.

**Deformable superquadric maths** (`deformable_sq.py` (ROS package, removed)).

- **Same distance as SuperFlex's training loss** (`superflex/loss/utils.py::sdf_batch`): radial distance $\lVert x_{local}\rVert\,(1 - F^{-\varepsilon_1/2})$, with the norm taken before undoing the deformation. It is not Euclidean once the primitive bends, so evaluation uses Euclidean Chamfer (F4).
- **Stable bending.** SuperFlex divides by $k$, which loses the bend in float32 for small $k$. The maps are rewritten in terms of $kw$, so $k = 0$ is exactly the identity and float32 matches float64 to 2e-7.
- **Rigid parity.** With $\tau = k = 0$ the results are bit-identical to `superdec_utils`, so both backends are scored by one code path.
- **Units:** `bending_k` is in 1/length and is divided by the object scale when denormalising.
- **Tests:** 16 in `test_deformable_sq.py` (ROS package, removed), including parity with SuperFlex's own code (these need the `superflex/` checkout and its built `fast_sampler`).
- **Known issue (not fixed):** `superdec_utils.surface_samples` builds its grid in float32, so for boxy primitives ($\varepsilon \approx 0.1$) the pole and meridian vertices land on the wrong side and the mesh folds (test box area 3.757 vs. 3.620). `deformable_sq` avoids this (`POLE_EPS`). Fixing `superdec_utils` would change merge results and needs its own baseline.

**Backend runner** (`superflex_utils.py` (ROS package, removed)).

- `make_runner(backend, repo_root='.', checkpoint_dir='', **kwargs)` returns a `SuperDecRunner` or a `SuperFlexRunner`. An empty `checkpoint_dir` selects `normalized` (SuperDec) or `robust` (SuperFlex).
- The runner runs in stages: `prepare_batch` → network → merge/LM → `postprocess`. Each call stores per-stage times in `last_timings`; `profile=True` synchronises CUDA so the times are exact.
- `SuperFlexRunner` uses the same preprocessing and adds `tapering` (P, 2), `bending_k` (P, 3) **in 1/m** and `bending_a` (P, 3) in rad, in (z, x, y) order. **Merge and LM are forced off**, because they fit rigid shapes and would drop the deformations.
- The refactored `SuperDecRunner` is bit-identical to the previous code in 6 configurations (recorded network output, snapshot `20261022_150609`).
- **Tests:** 8 in `test_superflex_runner.py` (ROS package, removed). The CUDA tests need the venv on `PATH` as an **absolute** path:

  ```bash
  cd src/intel_realsense && PATH=$(realpath ../../.venv/bin):$PATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../../.venv/bin/python -m pytest test/test_superflex_runner.py
  ```

**Node integration** (`superdec_node.py` (ROS package, removed), `sq_launch.py` (ROS package, removed)).

- New parameters / launch args `backend` and `checkpoint_dir` (empty = backend default). With `superflex`, the `merge*` / `lm*` parameters are ignored.
- **New topic `~/superquadrics`** (`sensor_msgs/PointCloud2`, one 84-byte record per primitive; layout in §3). A `PointCloud2` keeps the header (frame, stamp) and needs no new interface package on the Windows/WSL client. A typed message remains the long-term option (§6).
- **Markers** are drawn with `deformable_sq.surface_mesh`, so SuperFlex primitives appear deformed in RViz.
- **Tests:** 4 in `test_superdec_node.py` (ROS package, removed) (ROS sourced).
- **ROS 2 check** (snapshot replay, single run): both backends publish one record per marker, in the input frame. Warm service time for 4 objects: SuperFlex 0.07–0.08 s, SuperDec 0.15–0.17 s.
- The installed package is a copy: run `colcon build --packages-select intel_realsense` before `ros2 launch intel_realsense sq_launch.py`.

**Offline bench** (`superdec_offline.py` (removed)).

- `--backend {superdec,superflex}` (default `superdec`); an empty `--checkpoint-dir` selects the backend default.
- With `superflex`, `--merge` and `--lm` are ignored with a message.
- The radial error is deformation-aware. The report adds `|taper|max` and `|k|max` (1/m), also in `--json`.

  ```bash
  python scripts/superdec_offline.py --backend superflex --canonical --denoise --complete --uniform --json runs/sf.json
  ```

**Five-segmenter evaluation.**

- **Setup:** `eval_segmentation.py` with SuperFlex `robust` on all five front ends (geometric, U²-Net, U²-NetP, FastSAM-s/x). GraspNet RealSense scenes 90–99, stride 8, 640×480: **1,600 frames** (320 per method). SQ on every 4th frame; canonical + denoise + complete + uniform; RTX 4080 Laptop.
- **Coverage:** 399 scored batches, 2,281 matched objects. One U²-NetP frame (scene 91, view 192) had no instances; SuperFlex never returned an empty prediction.
- **Result:** FastSAM-x + SuperFlex is best on every quality metric: Chamfer-L1 **10.343 ± 1.957 mm**, Chamfer-L2 **324.181 ± 277.768 mm²**, radial error **8.573 ± 3.062 mm**, F-score **0.1009 ± 0.0322** (frame means ± std; no significance test, no paired SuperDec run).
- **Note:** the U²-Net module removed in `7910c47` was restored from `7910c47^` only inside ignored run artifacts; no source changes were made.
- **Data:** CSVs in [metrics_sq/20261103_superflex](../../../docs/metrics_sq/20261103_superflex); original CSVs untouched; combined table in the [metrics README](../../../docs/metrics_sq/README.md). Consistency checks on the CSVs passed.

**Pending:** paired SuperDec vs. SuperFlex experiment, full-object occupancy GT, and repeated isolated timing.

### 2.3 ROS 2 integration

#### Step 11 — `superdec_node`

`superdec_node.py` (ROS package, removed) turns the instance cloud into superquadrics:

- **Separate node**: loading torch/CUDA and running inference would stall the 30 Hz segmentation callback.
- **Inputs**: `/fastsam_node/foreground/points` and the table plane on `/fastsam_node/foreground/plane`, published **latched** (`TRANSIENT_LOCAL`) as `[nx, ny, nz, d]` so the node gets it even if it starts late.
- **Batching**: every instance with ≥ 512 points (up to 8) is resampled to `(4096, 3)` and stacked into `(K, 4096, 3)` for **one** forward pass.
- **Output frame**: the canonical rotation and normalisation are undone, so primitives land back in the camera frame.
- **Triggering**: a 1 Hz timer plus an on-demand `~/decompose` service. Inputs use a reentrant callback group and the work a mutually exclusive one, under a `MultiThreadedExecutor`, so new clouds keep arriving while inference runs. A failed frame is logged without killing the node.
- **Merge parameters**: `merge`, `merge_tol` (1.3), `merge_grid` (5), `merge_cap` (192), `merge_trim` (0.01), `merge_adjacency` (0.05), `lm` (false), `lm_steps` (5); all exposed in the launch file. See Step 10c.
- **Visualisation**: `MarkerArray` on `~/primitives`, one `TRIANGLE_LIST` per primitive (since F3 built by `deformable_sq.surface_mesh` in the primitive's frame, $(R+1) \times (2R+1)$ grid with `resolution` $R$ = 12, deformed for SuperFlex), a `DELETEALL` first, and golden-angle colours per instance. The parameters themselves go out on `~/superquadrics` (§3).

#### Step 12 — Launch file

`sq_launch.py` (ROS package, removed) starts `fastsam_node` and `superdec_node` with all the arguments exposed.

#### Step 13 — Headless prompting: `prompt_cli`

Prompting used to require the OpenCV window (`t` key) and a dedicated `gnome-terminal`, since `ros2 launch` does not forward stdin. `prompt_cli.py` (ROS package, removed) decouples it:

- **Separate node** run with `ros2 run intel_realsense prompt_cli` in any terminal; works with `show_window:=false`.
- **Keys**: `t` types a comma-separated prompt, `c` segments everything, `s` captures the current frame (see Step 15), `q` quits. Piped stdin publishes one prompt per line (`echo "cup, bowl" | ros2 run …`).
- **Interface**: `std_msgs/String` on `/fastsam_node/prompt`, latched (`TRANSIENT_LOCAL`, depth 1) on both ends so a late `fastsam_node` still gets the last prompt.
- `fastsam_node` no longer blocks on `input()`; the window keeps only `q` (quit) and `s` (save). The `gnome-terminal` prefix was removed from the launch file.
- The topic is the entry point for a future VLA module that decomposes complex instructions into FastSAM prompts without pausing segmentation.

#### Step 14 — Windows Support
Since Isaac Sim runs locally on a Windows machine at the lab and it will be the simulator needed to develop tests and model trainings, a Windows support for the code was required. See the [Windows initial setup guide](../../../WINDOWS_SETUP.md) for more details about the implementation.

#### Step 15 — Headless figure capture

To document the pipeline stages without a display, `fastsam_node` exposes a `~/capture` service (`std_srvs/Trigger`), triggered with `s` in `prompt_cli` (or `ros2 service call /fastsam_node/capture std_srvs/srv/Trigger`). It writes the latest processed frame with `cv.imwrite` only, so it works with `show_window:=false`, to `captures/<timestamp>/`:

- `1_rgb.png`: raw colour frame.
- `2_depth.png`: aligned depth, TURBO colormap (near = red) stretched over the 2–98 % depth percentiles; holes in black.
- `3_ransac_filtered.png`: colour frame keeping only the pixels raised more than `plane_clearance` above the RANSAC table plane (after flying-pixel rejection).
- `4_masks.png`: the FastSAM masks that passed the table filter (and the CLIP prompt, if any) blended over the colour frame.
- `info.txt`: prompt, mask count, depth colormap range and plane coefficients, for figure captions.

#### Steps 16–18 — Two-camera calibration and fusion (discarded)

To complete the single-view clouds (challenge A), a second D435 was placed facing the first one across the table. The work covered ChArUco extrinsic calibration (`calibrate_extrinsics`, Step 16), an RViz overlay of both views (Step 17) and a fusion node (`fastsam_fusion_node`, Step 18) that matched instances across views and fed one fused cloud to `superdec_node`. Design, results and open issues are archived in [MULTICAM_SESION.md](MULTICAM_SESION.md).

**Discarded (2026-11): the pipeline stays single-camera.** Reasons:

- **SuperFlex removes the need.** The `robust` checkpoint (Step 10d) is fine-tuned on partial clouds, so one view is enough. The second camera was a workaround for SuperDec, which was trained on closed shapes.
- **Recalibration burden.** The extrinsics must be redone whenever either camera moves (~6 board stations per run).
- **Unreliable calibration.** Accepted only provisionally (rotation spread 0.511° vs. 0.5° limit); two runs differed by ~3 cm / 2.9° without explanation; the back camera reads depth ~1–1.6 % short.
- **Never tested on the real rig.** Validated only offline on GraspNet, with views ≤ ~94° apart vs. ~180° on the rig.
- **Cost and limits.** ~300 ms per frame pair vs. 107 ms single-view; ~2.3 Hz end-to-end with SuperDec; no hardware sync, so static scenes only.
- **Integration overhead.** Each extra camera would also need its own mount and calibration to the robot base frame.

No single-view vs. fused SuperDec comparison was recorded. The calibration and fusion code is kept locally but is git-ignored and no longer registered in `setup.py`.

### 2.4 ROS-free inference for the future VLA (`dsqvla`)

The goal of this stage is a **single Python script** that does the whole perception job, from the camera to the superquadrics, without ROS. It follows the layout of `DexGraspVLA/inference.py`, so the planner and the policy can later be added to the same loop.

#### Step 19 — SuperFlex only (SuperDec removed)

SuperDec is no longer used, so its code was deleted and the pipeline now runs **only SuperFlex**.

- `superdec_utils.py` was **deleted**. The parts SuperFlex still needs (denoise, shell completion, canonical rotation, uniform resampling, normalisation, stage timer and the runner) were moved into `superflex_utils.py` (ROS package, removed), which is now the single module for the decomposition.
- The closed-form merge and the LM refinement (Steps 10–10c) only made sense for rigid SuperDec primitives, so they are **gone** together with their 24 tests (`test_superdec_merge.py`). Steps 8–10c stay in this logbook as history.
- The rigid inside-outside function moved into `deformable_sq.py` (ROS package, removed) as `rigid_log_inside_outside`.
- `make_runner(repo_root, checkpoint_dir, **kwargs)` no longer takes a `backend`; it always builds a `SuperFlexRunner` (default checkpoint `superflex/checkpoints/robust`).
- Adapted scripts: `superdec_node` (no `backend`, `merge*`, `lm*` parameters), `sq_launch.py` (same arguments removed), `superdec_offline.py` (no `--backend`, `--merge*`, `--lm*`) and `eval_segmentation.py` (only `--superflex` and `--sq-every`; the `sd_*` columns are gone). Node and script names were kept so topics, RViz configs and docs still work.
- Tests after the change: 78 passed, 3 skipped (ROS-dependent evaluator tests).

#### Step 20 — Camera through the RealSense SDK (`pyrealsense2`)

The `realsense2_camera` ROS driver is replaced by the official Python SDK, read directly inside the script.

- **Install:** `pyrealsense2==2.59.2.11152` in the venv (added to [requirements.txt](../../../requirements.txt)). It is the same version as the apt `librealsense2`, so the udev rules match. It brings no other dependency and works next to `torch`, `open3d`, `cv2`, `ultralytics` and even `rclpy`.
- **Wrapper:** [camera.py](../../../dsqvla/decomposition/camera.py) (`RealSenseCamera`) gives the same images the ROS pipeline used: BGR colour + depth in metres **aligned to the colour image**, after the SDK spatial / temporal / hole-filling filters and the 5×5 median blur. The intrinsics come straight from the SDK (`fx = fy ≈ 608.9`, `cx ≈ 323.6`, `cy ≈ 244.1` on our D435).
- **Record and replay:** a live session can be recorded and replayed later through the same filters, frame by frame (no frames dropped). librealsense 2.59 writes **ROS 2 bags, so the file must end in `.db3`**; ~11 MB per second at 640×480.
- **Measured:** D435 (SN `926522072420`, USB 3.2) at ~28 FPS, 99 % valid depth.
- Only one process can stream the camera: stop `realsense2_camera` before running the script.

#### Step 21 — The `dsqvla` package and its inference script

New top-level package, independent of ROS:

```
dsqvla/
├── inference.py            # SQPerceptionSystem: the main loop
├── inference.sh            # launcher (cd to repo root + venv)
├── inference_utils/
│   ├── config.yaml         # every setting, see Step 23
│   ├── utils.py            # config, logging, stdin commands, saving
│   └── visualization.py    # OpenCV window and viser scene
└── perception/
    ├── camera.py           # RealSense SDK wrapper (Step 20)
    ├── bgrem_utils.py      # depth filtering, table RANSAC, instance clouds
    ├── fastsam_utils.py    # FastSAM + table filter + text/box prompts
    ├── superflex_utils.py  # SuperFlex preprocessing, runner and metrics
    ├── deformable_sq.py    # deformable superquadric maths and meshes
    └── sq_records.py       # flat parameter records and meshes per object
```

- The `perception/` modules are **copies** of the ROS package modules with every ROS import removed. Until the ROS package is retired, a fix in one copy must be repeated in the other.
- **Box prompts** were added to FastSAM: each `(x1, y1, x2, y2)` box picks the mask that best matches it. Text and box prompts can be combined; the result is the union of both selections.
- **One loop, no threads:** read frame → table RANSAC → FastSAM → instance clouds → SuperFlex (up to `max_instances` objects with at least `min_points` points) → display → save if asked.

```mermaid
  flowchart LR
    CAM[RealSense SDK<br/>colour + aligned depth] --> TAB[Table RANSAC]
    TAB --> P{Prompt?}
    P -- no --> WAIT[Wait: only stream<br/>and keep the plane]
    P -- text / box --> SEG[FastSAM + table filter<br/>+ prompt selection]
    SEG --> CLD[Instance clouds]
    CLD --> SF[SuperFlex]
    SF --> OUT[Window / viser / run folder]
    USER[stdin, mouse drag<br/>or planner set_prompt] --> P
```

- **Measured (live, first version that segmented everything):** ~5 FPS, 18 masks, 8 objects, ~30 superquadrics per frame; segmentation ~40 ms and SuperFlex ~155 ms. A 612-frame recording replayed to the end at ~13 FPS with SuperFlex every 2nd frame.
- **Fixed bug:** commands typed together (e.g. `zz` then `s`) were delayed until the next input, because Python's stdin buffer hid them from `select`. stdin is now read directly from the file descriptor.

#### Step 22 — Segment only what is asked for

Segmenting every object in the scene wasted GPU memory and time and was not useful for the application. The script now **waits for a prompt**:

- **Without any text or box prompt** only the camera and the table plane are updated (the plane stays ready for the first prompted frame). FastSAM and SuperFlex do not run.
- **With a prompt** (typed, a box dragged in the window, passed on the command line or sent by a planner) the prompted objects are segmented and decomposed **on every frame** until the prompt is cleared.
- **Planner entry point:** `SQPerceptionSystem.set_prompt(texts=None, bboxes=None)`. `texts` is a comma-separated string or a list; `bboxes` is a list of `[x1, y1, x2, y2]` in colour-image pixels. Calling it with no arguments makes the loop wait again. A wrong box raises a `ValueError` and leaves the current prompts untouched.
- Clearing the prompts also clears the stored superquadrics and the viser scene and gives the cached GPU memory back (`torch.cuda.empty_cache()`).

| Situation (replay, `nvidia-smi`) | GPU memory |
|---|---|
| Waiting for a prompt | 268 MiB |
| Prompt `cup`, then `cup` + one box | ~1.3 GB |
| Prompts cleared again | 952 MiB (weights and CLIP stay loaded) |

With the prompt `cup`: 1 mask, segmentation ~110–120 ms, SuperFlex ~26–31 ms.

**Limitations.** FastSAM still segments the whole image internally and only then keeps the prompted masks, so a prompted frame costs about the same as before; the saving comes from idle frames and from SuperFlex fitting 1–2 objects instead of up to 8. The first prompted frame takes ~3 s because the models (and CLIP) warm up on first use. Both points are the next work (see §6).

#### Step 23 — How to run the inference

Run from anywhere with the launcher (it moves to the repository root and activates the venv):

```bash
bash dsqvla/inference.sh                                     # live camera, wait for a prompt
bash dsqvla/inference.sh --prompt "mug, red can"              # start with a text prompt
bash dsqvla/inference.sh --bbox 200 150 400 350 --record     # start with a box, record the session
bash dsqvla/inference.sh --bag logs/dsqvla/<run>/camera.db3   # replay a recording
bash dsqvla/inference.sh --set superquadrics.max_instances=4 segmentation.conf=0.6
```

**Command-line flags**

| Flag | Effect |
|---|---|
| `--config PATH` | Use another YAML file (default [config.yaml](../../../dsqvla/inference_utils/config.yaml)) |
| `--bag PATH` | Replay a recording (`.db3` or `.bag`) instead of the live camera |
| `--record [PATH]` | Record the live session to a `.db3`; without a path it goes to `camera.db3` in the run folder |
| `--serial SN` | Use this camera (default: the first one found) |
| `--prompt TEXT` | Start with these comma-separated text prompts |
| `--bbox X1 Y1 X2 Y2` | Start with this box prompt; repeat the flag for several boxes |
| `--checkpoint-dir PATH` | Another SuperFlex checkpoint (default `superflex/checkpoints/robust`) |
| `--no-sq` | Segmentation only, no superquadrics |
| `--no-window` | No OpenCV window (headless; a status line is logged every 30 frames) |
| `--no-viser` | No viser 3D view |
| `--save-every-frame` | Save every processed frame (~2 MB each; use with care on long recordings) |
| `--set KEY=VALUE ...` | Change any config value, e.g. `camera.color=[848,480,30]` |

**Main config keys** (`--set` uses the same dotted names; relative paths are taken from the repository root)

| Key | Default | Meaning |
|---|---|---|
| `camera.serial`, `camera.bag`, `camera.record` | `''` | Same as `--serial`, `--bag`, `--record` (`record: auto` = run folder) |
| `camera.color`, `camera.depth` | `[640, 480, 30]` | Width, height, fps of each stream |
| `camera.filters` | `[spatial, temporal, hole_filling]` | SDK depth filters; `decimation` is also available |
| `camera.median_blur` | 5 | Median blur on depth (0 or 1 disables it) |
| `segmentation.weights` | `models/FastSAM-x.pt` | FastSAM weights (`FastSAM-s.pt` is lighter) |
| `segmentation.conf`, `segmentation.iou`, `segmentation.img_size` | 0.7, 0.85, 640 | FastSAM thresholds and input size |
| `segmentation.prompt`, `segmentation.bboxes` | `''`, `[]` | Initial prompts; both empty = wait |
| `segmentation.max_mask_ratio`, `min_above_ratio`, `min_blob_area` | 0.3, 0.5, 300 | Table filter of Step 6 |
| `segmentation.table.*` | Step 1 values | Depth range, RANSAC, `plane_clearance`, `freeze_plane` |
| `superquadrics.enabled` | true | Same as `--no-sq` when false |
| `superquadrics.denoise`, `complete`, `canonical`, `uniform` | true | Preprocessing of Step 8 |
| `superquadrics.min_points`, `max_instances` | 512, 8 | Smallest object and maximum number of objects |
| `superquadrics.every_n_frames` | 1 | Run SuperFlex only every N frames |
| `superquadrics.mesh_resolution` | 12 | Mesh detail for display and export |
| `visualization.window`, `viser`, `viser_port`, `point_size` | true, false, 8080, 0.002 | Views |
| `logging.root`, `logging.save_every_frame` | `logs/dsqvla`, false | Where runs go; save every frame |

**While running**

| Where | Input | Effect |
|---|---|---|
| Terminal | `t <text>` | Set the text prompt (comma-separated; `t` alone removes it) |
| Terminal | `b x1 y1 x2 y2` | Add a box prompt |
| Terminal / window | `c` | Clear all prompts and wait |
| Terminal / window | `s` | Save the current frame |
| Terminal / window | `q` (window: also Esc or closing it) | Quit |
| Terminal | `h` | Show the help |
| Window | Left-drag | Add a box prompt |
| Window | Right-click | Remove the box prompts |

**Outputs.** Each run creates `logs/dsqvla/<timestamp>/` (git-ignored) with `run.log`, the `config.yaml` actually used, the optional `camera.db3`, and one `frame_NNNNNN/` folder per save:

- `1_rgb.png`, `2_depth.png`, `3_ransac_filtered.png`, `4_masks.png` and `info.txt` (prompt, boxes, plane), as in Step 15;
- `objNN.ply` per object and `plane.npz`, so the folder can be passed directly to `scripts/superdec_offline.py --snapshot`;
- `superquadrics.npz` with one record per primitive (same layout as `~/superquadrics`, §3);
- `sq_objNN.ply`, a coloured mesh of each object's superquadrics.

#### Step 24 — VLM in the inference loop, and code-quality review (2026-12-02 → 2026-12-07)

**VLM integration.** `dsqvla/planner/dsqvla_planner.py` connects the untuned Qwen3-VL-4B-Instruct (served by `dsqvla/serve_vlm.sh`, pinned to revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`; override with `REVISION=`) to the live loop. The VLM splits a task into one-object steps, draws a box for the current object (bridged to a FastSAM mask by `dsqvla/grounding.py`), and checks step completion from before/after images, by default every 2 s (`planner.check_every_s`).

**Code-quality review (O1).** Baseline commit `bd97680` (40 tests). All 23 files were reviewed with the `clean-code-practices` skill (`code_review/DSQVLA_REVIEW.md`, not in git); fixes landed in 17 commits up to `f02ea53`. Behaviour changes:
- M1: a late step-check verdict is bound to the step that asked for it and can no longer complete the next step.
- Unknown `planner:` keys and unknown `--set` keys stop the program at startup; the planner is built once.
- A manual box/text prompt during a VLM task clears the VLM box.
- The unused `coordinator:` config section is removed; fixed-box runs write `task_id: manual` (was `d0`).
- Two runs started in the same second get separate run folders.

Result: 59 tests pass, `flake8 --max-line-length 120 --max-complexity 10 dsqvla` is clean (was 16 findings), golden replay and stub-VLM replay unchanged. Independent review: ACCEPT-WITH-LIMITS ([R1 review](../../../docs/thesis_evidence/reviews/O1_dsqvla_quality_REVIEW.md)); thesis numbers in `docs/thesis_evidence/THESIS_RESULTS.html#quality`.

**Still open:** `scripts/superdec_offline.py` and `scripts/eval_segmentation.py` still import `intel_realsense` (to be pointed at `dsqvla.perception`). The three small Should items from the review (plan W1.4a) were fixed in `d0a8d08`, `3028409`, `fa992f6`; all 62 tests pass. A coordinator recheck passed the 3 focused tests with no findings and flake8 clean; this was not a second independent R1 review.

*Update 2026-12-08:* `superdec_offline.py` was deleted (the inference viewer shows the primitives), and `eval_segmentation.py` was moved to `dsqvla` in Step 25.

#### Step 25 — SuperFlex moved into `dsqvla` (2026-12-07 → 2026-12-08)

**Goal.** Remove the third-party `superflex/` folder. Only the code `dsqvla` uses was copied, cleaned up, into `dsqvla/decomposition/superflex/` (MIT licence kept; PVCNN licence in `pvcnn/LICENSE`).

**What changed.**
- `perception/` was renamed `decomposition/` (`1e2bdbb`).
- Network, point encoder and PVCNN ops copied with the same layer names, so the checkpoints load unchanged (`75929ef`). Every change from the original is listed in the module docstrings.
- Checkpoints `robust`, `unsup_robust`, `base` now live in `models/superflex/` (not in git); `scripts/download_superflex_checkpoints.sh` fetches them. The `superflex` checkpoint was dropped.
- `make_runner(checkpoint_dir='')` and `SuperFlexRunner(checkpoint_dir, ...)` lost their `repo_root` / `superflex_root` arguments; no more `sys.path` changes.
- `scripts/eval_segmentation.py` runs without ROS. FastSAM uses the live functions; the geometric and U²-Net front-ends were restored into `scripts/retired_frontends/` so the benchmark still reports all 5 methods.
- `superflex/` removed (`fe0c6ac`). Its 16 files that were never in git (the root `.gitignore` rules `models/` and `src/` matched them) are archived in `code_review/evidence/O3/W3.6/`.

**Checks.** Same network outputs as the original (≤ 1.1e-5 with deterministic GPU settings); replay of `20261130_153437` unchanged with deterministic settings (6.7e-6); same speed (live 6.4 vs 6.2 FPS); benchmark metrics identical to 2026-11-03; 88 tests pass. Independent review R3: ACCEPT-WITH-LIMITS. Thesis numbers: `docs/thesis_evidence/THESIS_RESULTS.html#superflex`.

#### Step 26 — Action expert and superquadric injector, O4 (2026-12-11 → 2026-12-14)

**Goal.** Build the policy that moves the robot: DexGraspVLA's action expert, plus an injector that adds superquadric parameters to chosen blocks, as PointVLA does with point clouds. Plan PLAN-DSQ-04 (`code_review/`, not in git); feasibility report `code_review/FEASIBILITY_SQ_INJECTION_2026-12-11.html`.

**What was built** (`dsqvla/policy/`, branch `o4-sq-policy`, `bd65244..7f17af4`, not pushed):
- `action_expert.py`: 12 blocks, width 1024, written again from RDT's MIT code because DexGraspVLA has no licence. Same weight names as DexGraspVLA. Uses timm's `SimpleNorm`: timm's `RmsNorm` changed its formula after 1.0.12, and the same weights then give other outputs.
- `diffusion_policy.py`: DDIM (50 / 16 steps), noise matched to actions, action scaling, `freeze_base()`.
- `obs_encoder.py`: fixed camera (DINOv2 ViT-B) + target mask; wrist camera (ViT-L) optional with `use_wrist_camera` (1 370 or 2 739 tokens).
- `sq_features.py`: 22 features per primitive, the same for rigid and deformable, at most 16 primitives.
- `sq_injector.py`: set-pooling encoder and side branch; `start_block` and `n_blocks` in `config.yaml`. The output layers start at zero, so the untrained policy equals the base.
- `build.py` builds the policy from `config.yaml`. `requirements.txt` adds `timm==1.0.30` and `diffusers==0.43.0`.

**Checks.**
- Same outputs as the original expert at full size (difference 0.0) and as the original observation encoder (0.0).
- All 78 placements start equal to the base. 236 tests pass.
- Full base training fits the 12 GB GPU (bf16): batch 16 with one camera (9.9 GiB, 0.65 s/step), batch 8 with two (9.5 GiB, 0.71 s/step). Not reviewed.

**Synthetic test (W4.7).**
- Only the superquadrics tell the goal. Limits fixed beforehand: correct ≤ 50 % and shuffled ≥ 90 % of the base's error.
- Default blocks 9–12: 59 / 59 / 58 %, **missed**.
- Confirmation on 3 new seeds: blocks 1–4 pass (28–30 %), 5–8 pass (42–44 %), 9–12 fail (46–58 %). Shuffled was always 100 %.
- Yaw was the hardest value to learn.
- The default stays a placeholder; the skip-block test of the trained base will choose, and must include early blocks.

**Review R4.** ACCEPT-WITH-LIMITS, no Must findings. The tests caught 14 of 19 deliberate breakages; 4 tests were added for the other 5 (`431d892`). Thesis numbers: `docs/thesis_evidence/THESIS_RESULTS.html#policy`.

**Still open:** pin the DINOv2 `torch.hub` repo to a version; the licence request to the DexGraspVLA authors; training on demonstrations.

## 3. Current architecture

> **Note (2026-12-08):** this section describes the ROS pipeline, which was removed in `0e14f06` and is kept here as the design record. The current system is the ROS-free `dsqvla` (Steps 21–25): camera → table fit → FastSAM (prompt-gated) → SuperFlex from `dsqvla/decomposition/superflex/`, with checkpoints in `models/superflex/`. Its saved `superquadrics.npz` records use the field layout described at the end of this section.

### Data flow

```mermaid
flowchart TD
    RS[realsense2_camera<br/>align_depth.enable:=true]
    RS -->|color/image_raw| SYNC
    RS -->|aligned_depth_to_color| SYNC
    RS -->|camera_info, once| RAYS[Precomputed ray table]

    subgraph FS[fastsam_node]
        SYNC[ApproximateTimeSynchronizer<br/>100 ms] --> DEPTH
        DEPTH[Median blur + pass-through<br/>0.2 m &lt; Z &lt; 1.2 m] --> EDGE
        EDGE[Depth-scaled morphological gradient<br/>rejects flying pixels] --> PROJ
        RAYS --> PROJ
        PROJ[Back-projection to XYZ] --> RANSAC
        RANSAC[Vectorised RANSAC<br/>128 planes + SVD] --> ABOVE[Raised pixels<br/>&gt; 1 cm above table]
        SYNC --> SAM[FastSAM-x<br/>segment everything]
        SAM --> FILT[Table filter<br/>area, raised count, raised ratio]
        ABOVE --> FILT
        FILT --> CLIP[Optional CLIP text prompt]
        CLIP --> LAB[Overlap resolution<br/>+ sliver removal]
    end

    CLI[prompt_cli / VLA] -->|~/prompt, latched| CLIP
    LAB --> T1[~/foreground/mask]
    LAB --> T2[~/foreground/points<br/>x,y,z,instance]
    RANSAC --> T3[~/foreground/plane<br/>latched]

    subgraph SD[superdec_node, timer or on demand]
        PRE[denoise → complete → canonical → uniform<br/>batched K×4096×3] --> NET[SuperFlex robust]
        NET --> BACK[Back to camera frame]
    end

    T2 --> PRE
    T3 --> PRE
    BACK --> MK[~/primitives<br/>MarkerArray]
    BACK --> SQ[~/superquadrics<br/>PointCloud2 records]
    SQ -.pending.-> VLA[VLA / grasp planner<br/>Franka Emika]
```

This is the ROS pipeline. The ROS-free equivalent, with prompt-gated segmentation, is `dsqvla` (§2.4). The pipeline is single-camera. The two-camera fusion variant (`fastsam_fusion_node`, `sq_launch.py fusion:=true`) was discarded; see Steps 16–18 and [MULTICAM_SESION.md](MULTICAM_SESION.md).

### `fastsam_node` interface

| Topic / service | Type | Content |
|---|---|---|
| `~/foreground/mask` (pub) | `sensor_msgs/Image` (mono8) | Binary object mask |
| `~/foreground/points` (pub) | `sensor_msgs/PointCloud2` | `x, y, z, instance` |
| `~/foreground/plane` (pub, latched) | `std_msgs/Float64MultiArray` | `[nx, ny, nz, d]` |
| `~/prompt` (sub, latched) | `std_msgs/String` | Comma-separated text prompt (from `prompt_cli` or the VLA) |
| `~/snapshot` (srv) | `std_srvs/Trigger` | Dumps the latest instance cloud to `snapshots/<timestamp>/objNN.ply` + `plane.npz` for the offline bench |
| `~/capture` (srv) | `std_srvs/Trigger` | Saves RGB, depth, RANSAC-filtered and mask-overlay PNGs of the latest frame to `captures/<timestamp>/` |

### `superdec_node` interface

| Topic / service | Type | Content |
|---|---|---|
| `~/primitives` (pub) | `visualization_msgs/MarkerArray` | One deformed mesh per superquadric, for RViz |
| `~/superquadrics` (pub) | `sensor_msgs/PointCloud2` | One record per superquadric, input cloud's header (layout below) |
| `~/decompose` (srv) | `std_srvs/Trigger` | Run SuperFlex on the latest cloud |

| Parameter | Default | Meaning |
|---|---|---|
| `checkpoint_dir` | `''` | Empty → `superflex/checkpoints/robust` (relative to the working directory, which must be the repo root) |

Plus the preprocessing parameters of Step 8 (`denoise`, `complete`, `canonical`, `uniform`), `resolution`, `rate`, `min_points`, `max_instances`, `device`, `verbose`. The `backend`, `merge*` and `lm*` parameters were removed in Step 19.

**`~/superquadrics` layout** (`point_step` 84, little-endian, `height` 1, `width` = number of primitives; read it by field name): `x y z` centre (m), `qx qy qz qw` orientation, `sx sy sz` half-axes (m), `eps_prof eps_sect`, `taper_x taper_y`, `bend_k_z bend_k_x bend_k_y` curvature (1/m), `bend_a_z bend_a_x bend_a_y` angle (rad), all `FLOAT32`, then `instance` (`INT32`, the label of `~/foreground/points`). Deformation fields are 0 for a rigid checkpoint. A point $p$ of the canonical surface maps to $R\,B_z(B_x(B_y(T(p)))) + t$, see `deformable_sq.py` (ROS package, removed).

---

## 4. Design rationale

### Why a hybrid segmentation instead of pure geometry or a pure DL?

| | Depth + RANSAC | FastSAM alone | **FastSAM + table geometry** |
|---|---|---|---|
| Touching objects | Merged | Split | **Split** |
| Table / background masks | Never | Frequent | **Filtered out** |
| Floating outliers in 3D | Many (0.290) | — | **Few (0.022)** |
| Unknown objects | Fine | Fine (class-agnostic) | **Fine** |
| GPU | None | ~400 MB | ~400 MB |

The network answers *"which pixels belong together"*; the geometry answers *"is this an object on the table"* and provides the plane SuperDec needs downstream. Neither alone does both.

### Why not use the RealSense point-cloud topic?

| Data | Per frame | At 30 Hz |
|---|---|---|
| Depth `16UC1` 640×480 | 0.6 MB | 18 MB/s |
| `PointCloud2` XYZRGB | 6.1 MB | **184 MB/s** |

Besides 10× the DDS bandwidth, the unordered cloud loses the 2D grid, and with it morphology, the guided filter, mask–depth intersection and the image-space segmenter. The node back-projects locally only the pixels that survive the filters.

### Why the canonical frame matters

SuperDec was trained on ShapeNet, where objects stand upright with $+Y$ up. The cloud arrives in the camera optical frame (Y down, tilted), so for the network the objects lie in an impossible pose. **The RANSAC normal already is "up"**: the same plane removes the background, defines the canonical frame, and provides the floor for `--complete`. Measured: obj03 went from 9 to 5 primitives with `--canonical` alone.

### Why closed-form merging instead of gradient refinement?

For a perception module feeding a planner, latency dominates. The Adam refinement was 2× more accurate but 400× slower than the closed-form merge. The closed form keeps the PCA-seeded, permutation-aware fit that fixed the cylinder case and pays only for a grid of 225 candidates per group. Since Step 10c it also tries table-aligned and network-seeded rotations and refits only merged groups, so the network's primitives are kept wherever merging does not pay off.

### Why hand-written serialisation?

`point_cloud2.create_cloud` changes signature across ROS distros and iterates in Python; `tobytes()` is deterministic and ~50× faster. Decoding images from the raw buffer (`image_to_array`, honouring `step` padding and endianness) removes the `cv_bridge` dependency.

---

## 5. Open challenges

### A — Partial clouds (mitigated)

SuperDec expects closed shells; a single view gives only the visible face. `--complete` assumes a vertical prism over the silhouette, which fails for concave objects, handles and overhangs.

| Problem | How TSDF addresses it |
|---|---|
| Partial cloud | Observes the hidden faces |
| Synthetic walls | `--complete` no longer needed |
| Box bias | A full cylinder has an *observed* circular section |
| Flying pixels | Edge artefacts are inconsistent across views and average out |

**Status (2026-11-04):** multi-camera work is **discarded** (Steps 16–18, [MULTICAM_SESION.md](MULTICAM_SESION.md)); TSDF fusion (`open3d.pipelines.integration.ScalableTSDFVolume`) was not pursued. The single-view input is now handled by SuperFlex `robust`, fine-tuned on partial clouds (Step 10d). How well it recovers hidden faces on real captures has not been measured separately.

### B — Segmentation quality ceiling

Even FastSAM-x yields only 62% of objects with F ≥ 0.75 and 0.84 completeness. Low completeness means cropped objects (e.g. `plane_clearance` cutting the base), which SuperDec turns into wrong extents.

---

## 6. Task status

| Task | Status |
|---|---|
| Geometric background removal (depth + RANSAC) | ✅ |
| Depth-scaled flying-pixel rejection | ✅ |
| Colour-guided mask refinement | ✅ (Geometric method only) |
| U²-Net training and fine-tuning (GraspNet) | ✅ (benchmark only) |
| FastSAM + table-geometry segmentation | ✅ adopted |
| Segmentation benchmark on GraspNet-1Billion | ✅ |
| Touching objects | ✅ solved by FastSAM |
| Offline SuperDec bench + radial-error metric | ✅ (snapshot service + PLY export) |
| Closed-form primitive merging | ✅ then removed with SuperDec (Step 19) |
| Merge unit tests (`test_superdec_merge.py`, 24 tests) | ✅ then removed with SuperDec (Step 19) |
| `superdec_node` with batching and markers | ✅ |
| Launch file `sq_launch.py` | ✅ |
| Headless prompting (`prompt_cli`) | ✅ |
| Two-camera calibration and fusion (Steps 16–18) | ❌ discarded: single camera + SuperFlex `robust` ([MULTICAM_SESION.md](MULTICAM_SESION.md)) |
| Typed superquadric message + robot-frame TF | ⬜ pending (interim: `~/superquadrics` PointCloud2 records) |
| SuperFlex integration into pipeline | ✅  |
| SuperFlex metric evaluation and documentation| ✅ (2026-11-03) |
| SuperDec removed, SuperFlex-only pipeline (Step 19) | ✅ (2026-11-24) |
| Camera through `pyrealsense2`, record/replay `.db3` (Step 20) | ✅ (2026-11-24) |
| ROS-free inference script `dsqvla` (Steps 21, 23) | ✅ (2026-11-25) |
| VLM planner in the inference loop (Step 24) | ✅ (2026-12-02) |
| Code-quality review of `dsqvla`, O1 (Step 24) | ✅ (2026-12-07) |
| SuperFlex moved into `dsqvla`, `superflex/` removed, O3 (Step 25) | ✅ (2026-12-08) |
| Prompt-gated segmentation + planner `set_prompt` (Step 22) | ✅ (2026-11-25) |
| Model warm-up at start-up | ⬜ pending |
| Segmenter that only computes the prompted objects (no FastSAM "segment everything") | ⬜ pending |
| Primitives and parameters publication to Isaac Sim | ⬜ pending |
| VLA selection | ✅ DexGraspVLA controller as the action expert (Step 26) |
| VLA policy modification to receive primitives parameters | ✅ code and review (Step 26, 2026-12-14); training ⬜ pending |
| VLA training and evaluation with RL | ⬜ pending |
| Grasp planning / VLA integration | ⬜ pending |

---
