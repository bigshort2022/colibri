# OLMoE on Metal — execution brief, Revision 3

This is the portable companion to the [implementation plan](2026-12-15-olmoe-metal.md). It documents the decisions and checks, not permission to run benchmarks, contact a service, or publish code. This documentation branch does not include the private execution workspace, weights or raw measurements.

## Verify the plan

From the repository root:

```bash
set -euo pipefail
PLAN=docs/plans/2026-12-15-olmoe-metal.md
PIN=4a59097d21aaec370855f4cced72465afad8cd722c68574b79ad38d1ac86f424
printf '%s  %s\n' "$PIN" "$PLAN" | shasum -a 256 -c -
```

Stop on a mismatch. This hash covers the portable copy, which substitutes `${SANDBOX}` for workstation-specific paths. The execution checkout uses its own source pin. Never substitute one artifact for the other. Read the entire plan before starting. Bind any approved experiment to one revision, one set of binaries and a frozen run manifest. Do not mix results across revisions.

## Scope and handoff

- Work from the approved tokenizer and batched-prefill integration, not a release checkout. Confirm the cap 8/64 parity handoff, exact harness and fixture hashes, and the CPU regression tests. Do not recreate missing evidence from a different build.
- Isolate work by milestone and file ownership. Only independent slices of the same milestone may overlap. One lead integrates, runs named regressions after each merge and owns all timing. Stop on a failed gate. Keep CPU-only defaults and opt-in Metal; never continue a failed GPU request on CPU.
- Before resuming, inventory the existing submit, stream and expert probes, CPU KV16 control and lease validator. Reuse verified work, not old timing claims. For the baseline NLL driver use the immutable pre-hook CPU source and matching compiler settings. Never compare a post-hook build to itself.
- No changes to shared services, other workloads, the service Python environment or the official repository. No unapproved package installation or network dependency resolution.

## Measurement contract

1. **Local first.** Use the approved pinned local tools and checkpoints. Freeze the schedule, arm identities, binaries, hashes, effective settings, power state and run ID before timing. Reserve a quiet window with no concurrent builds or agent workloads. No `--allow-contended`. Retry busy admission at most once per minute within one 60-minute wait budget; otherwise report `BLOCKED` and reschedule.
2. **Attribute work.** CPU-only timing records admission without a lease. Each GPU submitter claims its own PID, verifies the active lease, drains, and releases before exit even on error. No parent or HTTP-client leases. Keep setup, monitoring and serialization outside caller timing. Bound work to 270 seconds inside a 300-second lease.
3. **Accept only clean evidence.** Require normal RAM, verified attribution, clean admission and release, and one-minute load ≤6 before and after. Require matching identity and lease, positive attributed GPU time for timed GPU work, complete telemetry and successful release without expiry. Dirty windows are diagnostic only. Preserve every attempt. A crash, retry or wrong output is not a noisy measurement.
4. **Limit disclosure.** Private run directories, `umask 077`, raw lease responses, load, timestamps, counters and process evidence stored locally. Share hashes, aggregate results, labels and redacted diagnostics only. Never publish prompt bodies, token dumps, logits, process lists, endpoint manifests or credentials.

## Milestone decisions

| Stage | Decision |
|---|---|
| M0 | Verify tokenizer, SERVE, prefill, 12/12 IDs and the four full-precision KV controls. Each loss delta ≤0.002 nats/token. Require zero submit errors, single median/p95 ≤0.40/0.80 ms and dependent median ≤1.0 ms. Use the plan's worst-prompt expert-kernel ratio: ≥1 proceed, [0.90,1) report shortfall first, below 0.90 repeat once cleanly. Two misses stop; a split result is inconclusive. |
| M1–M3 | Prove correct linkage, device execution, residency and real projection costs. Screen dense and ragged tile throughput early. Microbenchmarks cannot establish caller-visible parity. |
| M4 | Gate decode and correctness; record TTFT. Require matching-control forced logits, numerical loss checks, state and recovery proofs. |
| M5 | Gate grouped prefill, TTFT and decode regression on both prompts. |
| M6 | Offline only by default. Use in-process MLX as context and score absolute targets only. A live comparison is a separate decision. |
| M7 | Only for a demonstrated recoverable host gap or explicit owner request. Verify safe depth-one submission, rollback, identical IDs and paired off/on savings. Repeat offline proof. |

Revision 3 treats `stream` as a diagnostic reference. An existing stricter owner gate is separate: keep it in force until explicitly released. A proxy estimate cannot override a failed owner gate.

## Final comparison

Predeclare two warmups per arm per prompt, ten complete paired rounds per prompt, five AB and five BA, interleaved workload order and 128 greedy tokens. Default to zero replacements; if preauthorized, at most two spare pairs total for transient contention or load only. Repeat the entire pair in the original order, same session and deadline. Keep the first valid attempt at each position. Never replace a correctness failure, missing evidence or unfavorable timing.

- **Offline:** require Metal medians ≥120.8/112.0 tok/s and ≤0.0833/0.4323 s TTFT, short/long respectively. Current oMLX parity remains unverified.
- **Live:** only after an offline pass and separate owner approval. Require a dedicated, verified loopback worker with self-leasing, a single-run manifest, exact model and tokenizer, prompt-ID digest and explicit zero cache counts. No proxies, redirects, shared instances or protected ports. Verify emitted token counts per SSE chunk; do not infer them from re-tokenized text. Measure from caller submission through first and last visible delivery.
- **Score:** require the absolute targets plus paired C/oMLX median decode ≥1 and TTFT ≤1. The per-metric 95% bootstrap lower decode bound must be ≥0.95 and upper TTFT bound ≤1.05. Report order and time drift. No best-of-two selection or pooling. Distinguish `PASS`, `MISS`, `INCONCLUSIVE` and `BLOCKED`.

Report each threshold, measured value, label, load, test outcome, revision and remaining decision. No release, general scalability or multi-user claim follows from parity on two prompts.
