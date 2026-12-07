# REVIEW_D — PP5 Phase D post-run review, run pp5dg2_20261202T1627Z (R-PP5-GATE)

Plan abb1d6c5… §8 Phase D. CPU only, read-only on the run directory; fault checks on a /tmp copy (removed). Date 2026-12-02.
Run pins verified: run SHA256SUMS f84e8a53… (0 non-OK), run_summary 9650abbd…, receipts 4fd0280e…, HANDOFF 4eab4155…, release.json b7e51211… (+ `release.used`), freeze 6c29ea59….
Scripts and outputs (mine): `score_D.py/.out`, `account_D.py/.out` in this directory.

## Verdict: ACCEPT-WITH-LIMITS
Claim accepted: "Option A executed under contract: 385/385 frames, 385 attempts, 0 retries, 248/385 pass (strata PnP 27/72, lift 221/313)". No evidence of a scoring, accounting or teardown defect. Two items need action before the **next** PP5 gate (M-1, M-2 below); neither changes this run's numbers.

## 1. Re-score from raw reply bytes (my own scorer, `score_D.py`)
Own path: parse `choices[0].message.content` (strip ``` fences, `json.loads`, 0/1/≥2 entries), own norm1000→pixel (`round(x*W/1000)`, clip W-1/H-1), own IoU vs the freeze truth box, own thresholds 0.5 / 0.1. Cross-check path: pinned planner replay (`g._replay`) + `g.classify`, and frozen `g.rescore`.
- 385/385 raw reply files: sha256 == ledger `attempt_outcome.reply_sha256` == sidecar `body_sha256`; `reply_bytes`, `meta_sha256`, status 200, request_id/ordinal binding, `content_sha256` all match. 0 bad.
- Own parser == ledger result rows (category, IoU to 1e-9, boxes) for all 385: 0 diffs. Pinned replay == ledger rows: 0 diffs. `g.rescore` returns 385 without Blocked.
- Reproduced: pass 248, low_iou 19, wrong_target 41, abstain_ambiguous 44, abstain_no_target 33, format_reject 0. PnP 27/72, lift 221/313. Grounded n=308, median 0.74932, IQR [0.65026, 0.79969]; all-frames median 0.7078, IQR [0.0, 0.7871]. Relay p50 2.1111, p95 3.7816, max 4.2375 s.
- Strata (new, from my run): PnP = 27 pass, **44 abstain_ambiguous**, 1 wrong_target; lift = 221 pass, 33 abstain_no_target, 19 low_iou, 40 wrong_target. All 44 ambiguous replies have exactly 2 boxes and every one contains a box with IoU ≥ 0.5 to the truth. So the PnP shortfall is the known design property (the planner grounds against the whole pick-and-place sentence and lists both objects), not a parse defect; lift errors are real model misses/abstains.
- Order of results == freeze order A; ordinals 1..385 contiguous; one debit per frame.

## 2. Accounting
- Ledger: own chain recompute OK (1542 rows, tip 47579572…); frozen `Ledger.records()` accepts; per frame exactly `admit, debit, attempt_outcome, result`; all `attempt==1`, reserve 2 per admit (×(1+max_retries)); `complete` row attempts 385, unrun []. Max ordinal 385 ≤ 400.
- Receipts (server side): 1156 rows = init + 385×(ingress, response_start, http_complete); chain and per-row sha256 over canonical body verified; every debit's request_id/ordinal matches exactly one of each, status 200; ingress order == debit order; one writer and one config sha.
- sandbox.out: 385 `POST /v1/chat/completions` access lines (the other 24 "POST" lines are vLLM route listings at startup). debits = ingress = server POSTs = 385.
- Release: `release.json` b7e51211… with `release.used` (O_EXCL) present; a second `mark_used` is refused ("release file already consumed") — tested on the real release path without launching.
- launch.json: server argv/env keys match the launch delta (vllm serve, 127.0.0.1:8000, max-num-seqs 1, max-model-len 8192, two middlewares, `dsqvla.tools.pp5_server_receipts.PP4ReceiptMiddleware`); 6 cache binds + 3 GPU nodes only; env keys = B + VLLM_RPC_BASE_PATH (+ receipt config); runner argv `pp5_dev_grounding run --option A`. No Errno 30 in sandbox.err (only startup "Connection refused" from socat readiness probing).
- Time: ready 32.6 s; wall 910.8 s ≤ cut-off 1720 (cap 1800); teardown 0.05 s, no SIGKILL.

## 3. Disclosed deviations
**(a) Files written post-run by a deleted script — ruled TRUSTWORTHY DERIVATIONS, with a provenance limit.**
I re-derived each from runner-written raw data:
- `receipts.jsonl`: byte-identical to the layout-root original `/tmp/pp5dg-…/receipts/receipts.jsonl` (same sha 4fd0280e…); chain valid. `controller_anchor.json`, `controller_authorization.json`: byte-equal to the layout-root originals.
- `replies.sha256`: equals my recomputed sha of all 770 files.
- `results.jsonl`: equals `g.rescore` output exactly (385 rows, all keys).
- `metrics.json`: M1–M5, M7 and unrun_frames equal fresh `compute_metrics` (M6 equal to vram.jsonl: 10292 / 10364 MiB, 863 samples).
- `cases.json`: 150 cases, 0 unrun; `balance_after.json`: see (b).
- `run_summary.json`: values equal metrics.json and supervisor_report.json.
- `nvidia_smi_after.txt`: a 10:52:55 post-run snapshot (driver 595.112.07, 64 MiB, no compute apps); corroborated by `gpu_release.jsonl` but not re-derivable.
Limit: the script itself is gone, so I cannot audit it; trust rests on re-derivation, which passes. A tiny provenance label should go into the thesis evidence (see trust table). `gpu_minutes_estimate` 15.18 = supervisor wall 910.83 s / 60 (includes the 32.6 s server start; conservative).

**(b) `compute_balance_pp5` glob misses PP5 run dirs — CONFIRMED; classification: MUST-FIX before any further PP5 gate (accounting bug, not a result bug).**
`*/*/*/run/*` reaches PP4 `…/GROUND_CANARY/pp4-gc-v3/run/*` but not `PP5_DEV_GROUNDING/pp5-dg-v1/run/<id>`; I confirmed `RUN in glob('*/*/*/run/*')` is False and `*/*/run/*` is True. The failure mode is dangerous: the balance gate silently over-reports (782 instead of 397) and, because the run is not seen, its 385 requests are not reconciled either. Corrected balance by my count: 800 − 15 (runs/) − 3 (pp4gc3_…0504Z) − 385 = **397**, equal to `balance_after.json`. Note: at 10:55:10 (during my review, after the run) `dsqvla/tools/pp5_dev_grounding.py` changed on disk to sha 984fedca… (test file c2bb5946…); `_runs` now unions both globs. Before that edit the file was f13300c6… (pinned in candidate SHA256SUMS, the one the run used). The candidate SHA256SUMS now shows these two files FAILED, as expected, and no archived copy of f13300c6… is on disk. That fix is the right one, but it is an un-reviewed code delta after the run: it needs a delta review and a re-frozen manifest, and f13300c6… should be archived (`.orig`) so the run-time code stays recoverable. My cross-checks that call `g.*` (replay/classify/rescore/compute_metrics) ran against the new file and agree with the run; my own scorer does not depend on it. I did not diff the delta (no copy of the old file).

## 4. Teardown / GPU release / leftovers
- `gpu_release.jsonl`: first probe `released:false` (leftover pid 48590, compute app 10292 MiB, 10364 MiB used) at t=…297.66; second probe 0.56 s later `released:true`, no compute apps, 64 MiB. The frozen v2 `gpu_release_check` polls every 0.5 s until the window end and records `released` on the first clean probe; `still_held`/`probe_hang` only if none arrives. supervisor_report: `gpu_release: released`, incidents [], vram_incidents []. I accept this as within the rule (memory takes a moment to return after reap); no incident. vram.jsonl: 849/863 samples show the compute app, 64 MiB idle before and after.
- Live now: 0 vllm/bwrap/socat processes, 0 compute apps. Cache root `/tmp/pp4v3-pp5dg_pp5dg2_…-cache` absent. `/tmp/pp5dg-pp5dg2_20261202T1627Z` (layout root: config, controller, receipts, empty socket dir with `s.sock`) **still exists**; plan §3 says it is removed at close → minor deviation (L-4). Do not delete it until the evidence copies are re-verified (done here: byte-equal).

## 5. New fault checks (on a copy)
All detected: flip 1 byte in a reply body (Blocked: hash/ordinal binding); alter sidecar status (Blocked); swap two reply bodies (Blocked); delete a reply (Blocked: files ≠ debits); add a stray reply (Blocked); tamper one ledger row (LedgerCorrupt at record 52); truncate ledger mid-record (torn final line); tampered receipt row (own chain check fails); consumed release refused.
Known limit reproduced: dropping the last two ledger records (result + complete) at a record boundary is **not** caught by `rescore` alone (returns 384 rows) — chain-valid truncation is only guarded by the external `anchor/` dir (1544 files; the tip here is intact: 385 result rows + `complete`).

## 6. Trust labels
Runner-native (written by the runner/supervisor/server, raw): replies/*.json + sidecars, run/ledger.jsonl (incl. relay_s, bookkeeping_s, result rows), anchor/, server receipts (via layout root), sandbox.out/err, vram.jsonl, gpu_release.jsonl, supervisor_report.json, launch.json, release/used.
Derived (post-run script, re-derived and equal by me): receipts.jsonl copy, controller_*.json copies, replies.sha256, results.jsonl, cases.json, metrics.json, balance_after.json, run_summary.json. Not re-derivable: nvidia_smi_after.txt.

| Number | Value | Trust |
|---|---|---|
| frames run / attempts / retries / debits=ingress=POSTs | 385 / 385 / 0 / 385 | thesis-grade (runner-native, triple-reconciled) |
| M1 pass | 248/385 (strata required) | thesis-grade, only with M2 split + framing; dev-only, one session, correlated frames |
| M2 PnP / lift | 27/72, 221/313 | thesis-grade (derived but independently reproduced) |
| M3 grounded IoU n, median, IQR | 308, 0.749, [0.650, 0.800] | thesis-grade; state n=308 (grounded only); all-frames 0.708 [0.0, 0.787] counts non-grounded as 0 |
| M4 categories | 248/19/41/44/33/0 | thesis-grade; 44 ambiguous are all PnP two-box replies with a ≥0.5 box |
| M5 relay p50/p95/max | 2.11 / 3.78 / 4.24 s | thesis-grade as relay-through-sandbox timing (single host, single run) |
| M6 peak VRAM | 10292 MiB app / 10364 MiB total | thesis-grade (sampler, 863 samples) |
| wall 910.8 s | runner-native; GPU-min 15.2 | derived (wall/60), conservative |
| balance 397 | by my count | thesis-grade as accounting; the code (old f13300c6) said 782, fixed post-run |
| 0 pooled percentage without strata | — | rule observed in run_summary |

## 7. Must-fix / limits
Must-fix before any further PP5 gate (not for this run's numbers):
- M-1: the balance glob bug (see 3b): delta-review the 984fedca… fix, add a test that a run at `PP5_DEV_GROUNDING/pp5-dg-v1/run/<id>` is counted/reconciled, re-freeze manifests, archive f13300c6… as `.orig`.
- M-2: unreviewed post-run edits to pp5_dev_grounding.py and its test (same item): freeze them under a new hash before the next gate; candidate SHA256SUMS currently FAILS on these two files.
Limits:
- L-1: post-run derived files written by a deleted script (re-derived OK; keep the provenance label).
- L-2: tail truncation at a record boundary not detected by `rescore` alone; only `anchor/` guards it.
- L-3: `too_many_matches` classified ambiguous (none occurred); D2 smoke waiver stands; s2-03 ambiguity weakness applies — 44 PnP abstain_ambiguous are the same effect.
- L-4: layout root left in /tmp (plan: removed at close); `time_check.json` still carries the caveat "399 of 400 tested" (L3 from Phase B; this run used 385, so not exercised).
- L-5: first GPU-release probe `released:false` then clean 0.56 s later — within the frozen rule; kept as an observation. Orphan `pp4v3-proc-*` dirs in /tmp are test scratch, not run state.
- Framing (verbatim from run_summary): a single-session dev measurement, strongly correlated frames (effective n ≪ 385), not generalisation, not G1, not held-out, not manipulation readiness.
