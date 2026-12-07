# R-PP4-GATE — Phase D post-run review: pp4gc3_20261202T0504Z

**Verdict: ACCEPT-WITH-LIMITS.** No must-fix for the claim:
"Step 4 live shakedown executed under contract; result = 2/3 executed cases passed, stopped at s2-03 ambiguity failure."
The raw model reply for s2-03 was not stored, so I cannot quote it (L1). Everything else I could check agrees with the claim. I read the run dir only; the fault checks ran on copies, now deleted. No GPU use, and no candidate, plan, run or LOCKS file edited.

## Inputs (verified)
- Run `SHA256SUMS`: 0 non-OK. Candidate `SHA256SUMS` (v3.1): 0 non-OK. `release.json` sha256 176c5e202fa670ab… (matches the Orchestrator's note).
- Freeze `fd7ba7b9…` is the one in `launch.json` and the ledger `init` row.

## 1. Accounting (reconstructed by `verify_run_pp4gc3_0504Z.py`, output in `verify_run_orig.out`: 14 PASS)
| Item | Result |
|---|---|
| Ledger | 14 rows, hash chain valid (`prev` = sha256 of the previous line), no torn line |
| Anchor | 14 checkpoints, each equal to the sha256 of the ledger prefix of that length; no 015 |
| Attempts / debits | 3 debits (ordinals 1–3), 1 per case, 0 retries, 0 refunds, 0 resends. 3 of 12 attempts |
| Receipts | 10 records, chained, each record hash recomputed. init + 3 × (ingress, response_start, http_complete 200) |
| Reconciliation | ledger debit ids = receipt ingress ids (ordinal and id). Server log `sandbox.out` has exactly 3 `POST /v1/chat/completions` 200. The ledger and the server log agree |
| Payloads | each debit `payload_sha256` = freeze `body_sha256`; each admit `row_sha256` = freeze `row_sha256` (s2-01..03) |
| Balance | 800 − 15 (earlier runs, my v3 recompute `compute_balance`) − 3 = **782** |
| Wall | t0 → reaped 29.83 s (limit 900). Teardown took 0.05 s, no SIGKILL |
| GPU minutes | about 0.5 min (30 s wall with the GPU held) of 15; this is an estimate, not a meter |
| Ready | 23.76 s (limit 75) |
`compute_balance` in the repo still prints 785 because it does not scan this run's receipts; the 782 is by my addition. It is still in the rule's tolerance, but the Orchestrator's balance file should be updated by hand (L3).

## 2. Re-scoring (item 2)
- Frozen expectations (`_read_canary_freeze`, same scorer `_score_canary`): s2-01 GROUNDED, box [401,85,483,189]; s2-02 ABSTAIN `no_visible_target`; s2-03 ABSTAIN `ambiguous_multiple_matches` (needs 2 distinct boxes).
- s2-01: I recomputed with the frozen `evaluate._iou`. The archived decoded box [397,80,486,186] (from the 20261128 recovery run) against the truth gives **0.8555785123966942**, exactly the live ledger's `iou`. So the live box is the same, and temperature 0 reproduces to the last digit. I could not read the live box itself (L1).
- s2-02: ABSTAIN + `no_visible_target`, `match_count` 0, passed.
- s2-03: ledger `status GROUNDED`, `reason null`, `match_count 1`, `passed false`. `_score_canary` fails it on the status (GROUNDED ≠ ABSTAIN) alone. The rule is not a scoring or parsing defect: the planner's validated result is a single-box grounded answer. The same case in the 20261128 recovery run gave the same outcome. Its archived raw reply, for the earlier prompt and the same image, was a single `bbox_2d [447,278,583,472]`, label "cube", "a yellow cube … fully visible on the tabletop" (`predictions/s2-03/predictions.jsonl`). The live reply is not in the run dir. I call this a real model failure with strong corroboration, not a first-hand quote.

## 3. Stop and no-resend (item 3)
- Order is admit → debit → attempt_outcome → result for each case. After `result … failed_gate` (row 13) the next row is `stop` (row 14). Nothing after it.
- s2-04, s2-05 and `20261130_160301:frame:300` appear nowhere in the ledger, receipts or anchor. Only three ingress records exist. Only three POSTs reached the server.
- `ledger.jsonl.STOP` and `state/STOP.json` exist; the runner returned rc 2 with "Refused: s2-03 failed strict scoring". `launch` exited 0 with success true (the supervisor ran correctly; the canary refused). That is the designed shape of a clean stop.

## 4. GPU release (item 4)
- First probe (`gpu_release.jsonl` line 1): leftover pid 86848, compute app 87117 (10252 MiB), memory 10290 MiB. Second probe 0.57 s later: no leftovers, no apps, 30 MiB. Final result `released`.
- Plan rule (A1 and v2 `gpu_release_check`): the probe is polled every 0.5 s through the 840–900 s window, and `released` on any poll counts. `still_held` or `probe_hang` is only the outcome when no poll succeeds by the window's end. So the plan's rule accepts this. The first poll came right after teardown, while the driver was still freeing the process. I rate it a **transient, not an incident**, because the plan's written rule accepts a later poll in the window and the supervisor report shows `incidents: []`. It is recorded for the thesis as a measured release time of about 0.6 s.
- Leftovers: today `nvidia-smi` shows 0 compute apps; 0 bwrap/socat/vllm processes; `/tmp/pp4v3-pp4gc3_20261202T0504Z*` is gone (cache root removed); `cache_after_manifest.json` exists. `sandbox.err` has 0 "Errno 30" lines, so the v3.1 cache binds worked in the live run (L1 of v3.1 closes for this run).

## 5. Fault checks on copies (item 5) — `verify_tamper.out`
| Fault | Detected by |
|---|---|
| s2-03 `failed_gate` flipped to `ok` | chain broken at row 14, anchor drift, last-row check |
| Stop row dropped (truncation to 13 rows) | chain stays valid (known limit); caught by the anchor (the 14th checkpoint is extra) and the last-row check |
| A middle row deleted | chain broken, anchor drift, order check |
| Torn tail (20 bytes cut) | no-trailing-newline check |
| A receipt `status` edited | receipt hash recompute (broken at record 3) |
| A debit request_id changed | chain, anchor, and the ledger-vs-receipt id check |
All six were detected. The original dir passes all checks.

## 6. Verdict and thesis-grade numbers (item 6)
ACCEPT-WITH-LIMITS. The execution matches the contract: one launch, serial, 3 of 12 attempts, no resend or refund, stop on first failure, cases 4, 5 and the canary never sent, clean teardown and release, and no leftovers.

Thesis-grade (reconciled by ledger + anchor + receipts + server POST count, with frozen scorer):
- 3 requests used, 0 retries, 0 refunds; balance 782 of 800.
- s2-01 IoU 0.8555785 (≥ 0.50), pass. s2-02 abstain pass. s2-03 failed against ABSTAIN ambiguous.
- Result: 2 of 3 executed cases passed; 2 of 5 smoke-2 cases were never attempted, nor the canary frame.
- Server ready 23.8 s; relay latency 0.13 s to 2.08 s per request (ledger `relay_s`: 2.076, 0.131, 1.675); wall 29.8 s; teardown 0.05 s; GPU release within about 0.6 s.

Report with a caveat, not as headline results:
- GPU minutes about 0.5 (an estimate).
- Model-failure interpretation of s2-03 (the reply was not stored; supported by the archived run).
- "2/3": it is a stopped shakedown, so it is not a pass rate for the whole smoke set or for the canary.

## Limits
- L1: the live raw replies (boxes, text) were not saved to the run dir. The planner kept the result only, so s2-01's IoU and s2-03's single box rest on the ledger and the archived replies. Suggest the next run persists reply bodies (hash plus content) from the relay.
- L2: the first-probe leftover is rated transient per the plan's polling rule. If the owner wants a stricter rule, the window logic must change in a new plan.
- L3: `compute_balance` does not read this run's receipts; the balance 782 is a manual reconciliation.
- L4: truncation of the ledger tail (and of the STOP rows) is only caught through the anchor (the anchor lives next to the run, not on another host).
- L5: GPU minutes are wall-time estimates, not a meter. Release label still `pp4-gc-v2` in receipts and ledger (known).

## Files
`verify_run_pp4gc3_0504Z.py`, `verify_run_orig.out`, `verify_tamper.out` in `review/`. Scratch copies deleted. `review/SHA256SUMS` updated.
