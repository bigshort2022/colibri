# OLMoE on Metal: implementation plan

Build a native, fully resident Metal chain on `01ceab13` **after** `fix/olmoe-tokenizer-prefill`, following upstream CUDA’s whole-forward boundary rather than porting its runtime. One command buffer carries a decode token through every layer, routing, experts and head; prefill groups rows by expert on the GPU. I expect a large win over CPU and a credible shot at oMLX decode, not assured parity: the working estimate is **124/115 tok/s short/long** [E] with float16 KV on the device, and long TTFT needs **5.28 effective TFLOP/s** [E] including the cost of ragged expert batches. The main risk is sustaining enough bandwidth and matrix throughput with the actual signed weights and FP32 arithmetic; measure submission and the existing expert kernel's read rate on this Mac before building the chain.

> **Revision 3 — measurement policy.** Default to offline, clean, process-attributed measurements. A noisy window is **no decision**, not a slow result. Only a separately authorized, isolated oMLX comparison can establish live parity. See the [execution brief](2026-12-15-olmoe-metal-execution.md) for the revision pin and authorization boundaries. This portable copy omits workstation paths. Local experiments and execution branches referenced below are not bundled with the documents. The CPU fix is merged (`f47b1099`); M0's lease validator and `submit`/`stream` probes exist (`abcf43a6`) [F]. Their existence is not a performance result.

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task. Check boxes require evidence. This is a proposal, not authorization to execute, publish or touch a service.

**Goal:** Match warm, uncached, caller-visible oMLX decode and time to first token on both recorded prompts without changing the merged checkpoint, CPU defaults or sampling contract.

**Architecture:** `step()` selects one backend for the life of a model. Metal owns immutable weights, scratch and authoritative KV; C owns tokenization, request control, history, sampling and the returned logits. No layer boundary crosses back to C.

**Tech stack:** Existing C/OpenMP build, Objective-C++/ARC, runtime-compiled Metal Shading Language (MSL), Python test tooling only. No new runtime dependency in the default build.

## Evidence and conventions

- **[M] Measured here:** read only the length-prefixed JSON headers of `${SANDBOX}/colibri/c/olmoe_merged/model-00000.safetensors` through `model-00004.safetensors`. Across the five headers: 1,024 I8 vectors of 6,291,456 bytes, 1,024 F32 scale vectors of 4,096 elements, 64 BF16 square projections, 16 BF16 routers, 65 BF16 norm vectors and two separate BF16 vocabulary matrices; total tensor payload **7,412,649,984 bytes**. No weights evaluated, no build, GPU probe, timing or service request in this planning session; no new GPU label.
- **[C] Source facts:** `c/olmoe_merged/config.json`, `c/olmoe.c`, `c/st.h`, `c/sample.h`, `c/backend_metal.{h,mm}`, `c/Makefile` and the named source files below. Dimensions, dtypes, configuration values, source line numbers, API constants and existing flags inherit this label. `L=16, D=2048, H=Hkv=16, d=128, E=64, K=8, I=1024, V=50304, T≤4096`, `eps=1e-5`, `theta=10000`, `norm_topk_prob=false`. No bias, clipping, shared expert, grouped-query attention or tied head.
- **[A] Recorded experiment:** `reports/mlx-olmoe-ab/run-20261215-omlx/results.json` (`metadata`, `summary`, `pairs`, `oracle`) and `reports/mlx-olmoe-ab/ab_bench.py`. Machine, oMLX version, load and contention from `.omp-brief/METAL-PLAN.md` [B]: M4 Pro, 64 GB, macOS 26.4.1, oMLX 0.8.6rc1, load 13–15, `contended`. JSON has `omlx_version:null` and `colibri_dirty:true`; do not promote these to clean controls. All measured HTTP cache counts are zero [A].
- **[F] Integration evidence:** CPU fix `c2fce855`, `c/tests/test_olmoe_prefill.c`, `.worktrees/olmoe-metal-integration/.omp-brief/BRIEF.md`, its `reports/mlx-olmoe-ab/metal_gate.py` and `c/tests/bench_olmoe_metal.mm`. The CPU slice worktrees are not prerequisites. The prior M0 attempt (`$R/window-*/admit.json`, as inspected) yielded **0/60** admissions [F]. These are environment observations, not 60 failed kernel trials. Do not depend on temporary paths surviving.
- **[X] MLX experiment:** `.worktrees/mlx-c-olmoe/reports/mlx-c-olmoe/report.md` and `c/olmoe_mlx.c` in that worktree. **[G]** `docs/metal.md`, `c/backend_metal.h` and implementation. **[U]** `${SANDBOX}/qwen4-bench/colibri` at v2.4.0 `3f367b9` per [B], paths below relative to that clone.
- **[E] All other numbers** (including calculated quantities, proposed layouts, grid sizes, test data, tolerances, time budgets, forecasts, thresholds and command arguments) are design estimates or choices, **not measurements**. In tables a label applies to the whole row or column. Rates are tokens/s, times wall-clock unless marked GPU; GB is decimal, MiB/GiB binary. Short/long always in that order.

| Workload [A] | CPU decode / TTFT | In-process MLX decode / TTFT | oMLX decode / TTFT | CPU / MLX-q8 common prefix vs BF16 |
|---|---:|---:|---:|---:|
| 43 prompt tokens | 26.51 / 1.180 s | 121.26 / 0.230 s | 120.77 / 0.08324 s | 19 / 72 |
| 1,027 prompt tokens | 24.66 / 26.476 s | 112.76 / 0.614 s | 112.00 / 0.43228 s | 32 / 13 |

These are **prefix lengths**, i.e. zero-based first differing indices, not counts of mistakes. The MLX checkpoint uses affine q8 groups of 64, not the same quantized bytes. Use it for speed and the original BF16 checkpoint for quality. The older Qwen result (`${SANDBOX}/qwen4-bench/results/wall.tsv`, [B]) is not an OLMoE forecast.

## Execution contract and file map

Work only from the approved integration result, not the busy main tree, temporary slice heads or the MLX worktree. Verify the merged CPU contracts in M0; reserve a quiet interval before timing. Record the integrated commit and binary hashes. This base costs a small new `step()` seam and a Metal-specific loader; it keeps this release's SERVE protocol and tested CPU behavior. Port the **idea** of [U] `c/olmoe.c:2244–2319`, `c/olmoe_cuda_chain.h:occ_start/occ_layer/occ_forward/occ_done`, not GGUF, multiple devices or its recovery machinery. From [U] `c/kv16.h` port the rounding rule only (M0).

| File in execution checkout | Responsibility |
|---|---|
| `c/Makefile` | Modify `olmoe`, `backend_metal.o`, `metal-test`, add opt-in test/bench targets; preserve CPU targets. |
| `c/backend_metal.h`, `c/backend_metal.mm` | Add opaque C ABI and checked context lifecycle, compile OLMoE pipelines only on request, share Metal device/queue and selected pipelines, encode and submit. |
| New `c/olmoe_metal_kernels.inc` | MSL raw string literal included by `backend_metal.mm` for the OLMoE library only. No run-directory shader dependency. |
| New `c/olmoe_metal_chain.h`, modify `c/olmoe.c` | One private C include after `record_routes` and before `step`, with prototypes before `model_init`; config/weight checks, loading, state publication, mode selection and shutdown. No changes to `tok.h`, default CPU math or eviction. |
| New `c/kv16.h`, `c/tests/test_kv16.c`; modify `c/olmoe.c:attention` | Opt-in `KV16=1` CPU control: stored K and V rounded to float16 values. Unset keeps today's output byte for byte. |
| `c/tests/test_backend_metal.mm`, new `c/tests/bench_olmoe_metal.mm` | Synthetic device oracles and timed submission/bandwidth/shape probes using production encoders. |
| New `c/tests/olmoe_metal_driver.c`, `c/tests/check_olmoe_metal.py` | Opt-in real-model, protocol, forced-logit and failure tests; not auto-discovered by CPU-only CI. |
| `reports/mlx-olmoe-ab/ab_bench.py`, new sibling `metal_gate.py` | Preserve default harness; add opt-in per-arm measurement windows, raw token evidence, execution counters and result validation. If reports are absent, use the approved source copy below, not a different script with the same name. |
| `docs/metal.md` | At release only, document actual OLMoE behavior, measurements and limitations separately from GLM. |

**Proof convention.** All commands below are for a later authorized implementation, run in one Bash shell from its root. New targets/options are specified by the milestone introducing them. For each checkbox, add the named test first, run the stated proof and require the specific missing behavior to fail, implement the described change and rerun that proof. A build failure unrelated to the tested behavior is not a red test. Require exit 0 plus the stated numeric assertions on green. Stop on the first failed gate; isolate, correct and repeat that gate without relaxing it. Keep one reviewable change per green milestone. No performance claims from a partial kernel or a skipped test.

```bash
set -euo pipefail
umask 077
unset CHAT SERVE PPL CTX IDOT KV16 COLI_METAL NOGPU COLI_USAGE ROUTE_TRACE COLI_LOGIT_DUMP COLI_LOGIT_GAP OLM_METAL_STATS OLM_METAL_PREENCODE OLM_METAL_AHEAD
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${SANDBOX:?absolute path to the directory containing the local checkouts required}"
export SNAP="${SANDBOX}/colibri/c/olmoe_merged"
export BF="${SANDBOX}/colibri-mlx-ab/src"
export Q8="${SANDBOX}/colibri-mlx-ab/mlx-experts-q8g64"
export PY="${SANDBOX}/qwen4-bench/.venv-omlx/bin/python"
export PYTHONDONTWRITEBYTECODE=1
export SRC="${SANDBOX}/colibri/reports/mlx-olmoe-ab"
export AB=reports/mlx-olmoe-ab
export DOC="$SRC/run-20261210/long-doc.txt"
export OLD="$SRC/run-20261215-omlx/results.json"
R=$(mktemp -d /tmp/olmoe-metal.XXXXXX)
MK=$(command -v gmake || command -v make)
export R MK
"$MK" --version | head -1
shasum -a 256 "$DOC" "$SRC/ab_bench.py" "$SNAP/config.json"
```

Stop on hash mismatch: document `73bd4b2ee634b6cb45023d2fd16050d44e7aa4ce9afbd2cbfb69c1aad2d3a371` [A], config `272998dd7ba4846dcc682f0b5a46144f4bcd9dde8e94d2f17bd8e5cf2f23d6ce` [X], original harness `c255e44e8e837780939b26deec1c4f908925a039099f62147b68d8bf85068f5c` [F]. Use the recorded document, not the harness default `LICENSE`. GNU Make 3.81 is installed [F]; M1 addresses its missing stamp support. Never install into the service venv, contact `:8080` or `:8191`, or stop other workloads.

### Measurement policy — least access that answers the question

| Decision | Permitted work | Evidence and consequence |
|---|---|---|
| Is the implementation correct? | Local fixtures, CPU controls, offline scorer self-tests; GPU checks only in a released window. | Fail on wrong output regardless of timing. Untimed checks never qualify as performance measurements. |
| Is it fast enough to continue? | Lead alone, no concurrent builds or agents. Local submitter leases for M0–M5; M6 `offline` compares to in-process MLX. No service access. | Clean gates only. Offline results may meet historical targets, **not** prove current oMLX parity. |
| Is it as fast for a caller today? | Separate approval for M6 `final`, only after `offline` passes. Dedicated local worker, same q8 artifacts, no shared traffic. | Clean, paired, uncached wall metrics and verified token boundaries. Missing authorization or evidence → **unverified**. |

**Availability is not accuracy.** Reserve a quiet slot rather than weakening admission. Check `admit` and load once before loading weights; if busy retry at most once per minute, with a single 60-minute waiting budget per scheduled attempt [F/E], not per arm. Stop early on missing tooling or unverifiable attribution. If the slot never opens, return `BLOCKED`, admission counts, load range and redacted contention summary; arrange a different slot. No automatic restart, no `--allow-contended`, no killing processes, no subtracting background utilization from timings. If a clean claim ends dirty, keep its evidence as diagnostic only. This trades calendar time for trustworthy results without exposing a service.

**Trust boundary.** Use approved local executables and local model/tokenizer paths only, no remote model code or package resolution during a run. Pin the reviewed `gpu-axi` installation and its dependencies before the window; use its absolute executable as `$GPU_AXI` in **both** probe and harness, not a floating `npx -y` download. If unavailable, stop for provisioning outside this plan. Record tool versions and hashes once outside timing. Keep private raw sidecars under `$R` (directory 0700, files 0600), never commit them. Export only aggregates, hashes, labels and necessary diagnostics: not prompts, generated text, logits, full environments, usernames, process lists or endpoint credentials. Keep `topOther` locally; redact identifying fields in shared summaries. Hash the run manifest and evidence before review; this detects accidental changes, not a malicious local administrator.

## M0 — Establish the control and try to disprove feasibility first

**Files:** `c/Makefile`, `c/tests/bench_olmoe_metal.mm`, `reports/mlx-olmoe-ab/metal_gate.py`, new `c/kv16.h`, `c/tests/test_kv16.c` and CPU portion of `c/tests/olmoe_metal_driver.c`, `c/olmoe.c:attention` (opt-in control only); read [F]. No change to default engine behavior.

- [ ] **Control.** Confirm the merged `matmul_team`, `attention` parallel region, `packed_stride`/`pack_row`/`dot_q`, `moe_batch`, `record_routes`, `expert_get(...,NULL)` logical accesses and `expert_release` lifetime rules [F]. Preserve sparse-cap LRU, pinning, EMA and PILOT. Preserve the ByteLevel/NFC fixture and test registration. Run:

```bash
"$MK" -B -C c METAL=0 olmoe tests/test_tok_gpt2 tests/test_olmoe_serve_control tests/test_olmoe_prefill tests/olmoe_metal_driver
(cd c && ./tests/test_tok_gpt2 && ./tests/test_olmoe_serve_control && ./tests/test_olmoe_prefill)
cp c/tests/olmoe_metal_driver "$R/ctl-before"
cp c/olmoe "$R/cpu"
PILOT=0 HOT=0 IDOT=0 "$R/cpu" 64 8 c/ref_olmoe_real.json | grep -F 'Matching tokens: 12/12'
```

Pass: all three fixtures, zero tokenizer mismatches, all reference IDs. Verify the archived cap 8 and 64 equivalence proof [F] or its signed-off M0 handoff; if neither survives, stop for the owner's evidence rather than regenerating another team's benchmarks. Build the CPU-only driver against unchanged `olmoe.c` first, using the renamed-main include described in M2. For M0 it needs only `--nll FILE`: call `tf_nll` and report scored count and mean with `%.17g` in a machine-readable record. Do not change the public four-decimal `TF-NLL:` output [C].

- [ ] **KV precision control. CPU only: no GPU, no lease.** Port [U] `c/kv16.h`'s scalar `KV16_MAX`, `kv16_clamp`, `kv16_from`, `kv16_to`, `kv16_round_bits` and `kv16_round` including integer fallback, not AVX or `matmul_f32.h`. In `c/olmoe.c:attention`, after the K and V row stores (671–672 [C]), round both `hd`-length destinations only for `KV16=1`. Unset or `0` keeps FP32; [U] defaults it on, this checkout does not. New `tests/test_kv16` compares native and `-DKV16_INTEGER` round trips for ±0, ties to even, subnormals, ±65504 and beyond (clamped), and NaN classification. Keep the CPU driver target free of Metal dependencies.

```bash
"$MK" -B -C c METAL=0 olmoe tests/test_kv16 tests/olmoe_metal_driver
(cd c && ./tests/test_kv16)
"$PY" "$AB/metal_gate.py" ppl-refs --tokenizer "$BF" --doc "$DOC" --doc LICENSE --out "$R"
"$PY" "$AB/metal_gate.py" ppl-control --before "$R/ctl-before" --after c/tests/olmoe_metal_driver --dir "$R"
cp c/olmoe "$R/cpu"
```

`ppl-refs`: HF tokenizer, no added specials, truncate each text to 4,096 IDs. Write `ppl-N-dec.json` with one prompt token and `ppl-N-pre.json` with the first half as prompt in `c/ref_olmoe_real.json` format. Record hashes and lengths. `ppl-control` runs fresh checked subprocesses per file (`PILOT=0 HOT=0`, cap 64, 8 bits): before and after with `IDOT=0` and KV16 unset, after with `IDOT=1` and KV16 unset, after with `IDOT=0 KV16=1`. Reject missing/duplicate records, nonfinite means or counts other than `nfull−np`. Require identical before/after unrounded means with KV16 unset and `|NLL(KV16=1) − NLL(unset)| ≤ 0.002` at `IDOT=0` on **each** file [E]. Retain default CPU values for M4–M6. This tests loss, not byte identity; M4 checks outputs separately. Stop on drift; FP32 KV would cost long decode (~106 tok/s [E]). Run the tiny conversion tests before spending the full CPU sweep.

- [ ] **Measurement hygiene, before any GPU work.** Follow `skill://gpu-axi`. Extend [F] `metal_gate.py:gpu_window` and the standalone probe to use the pinned tool; restrict the submitter to its own PID. Calibrate only if attribution is unverified and the owner released the machine, then recheck. Run the following preflight, then use the lease commands **inside the submitter**, not separately from a shell:

```bash
: "${GPU_AXI:?absolute path to approved local gpu-axi required}"
export GPU_AXI
test "${GPU_AXI#/}" != "$GPU_AXI" && test -x "$GPU_AXI" || exit 1
command -v ram-axi
"$GPU_AXI"
uptime
"$GPU_AXI" admit --json
"$PY" "$AB/metal_gate.py" selftest
```

```text
$GPU_AXI lease claim --pid <getpid()> --purpose "OLMoE Metal" --max-seconds 300 --wait 30 --json
$GPU_AXI lease release <claim.lease> --json
```

**Admission → work → release.** CPU-only timing records `admit --json`, no lease. For GPU work, claim once per window before any submission. Use direct argument vectors, no shell interpolation. Validate the active lease before starting; drain/synchronize and release in `finally` before the PID exits, including cancellation and errors. Persist both raw responses, lease ID, PID and process start time, `uptime` and `os.getloadavg()` before/after, monotonic elapsed time, `label`, `otherGpuPct`, `topOther`, `ownGpuMs`, clock and memory-pressure evidence. Require admission, normal RAM, verified attribution, `clean` at both ends, load1 ≤6 at both ends, matching ID, state `ended`, reason `released`, no exited PID, duration in `(0,300)` seconds and `ownGpuMs>0` for GPU timing [F]. CPU admission must also be clean with normal RAM and the same load bound. A lease is not isolation; recheck at release. Bound operations to 270 s [E] to leave cleanup time; split long correctness sweeps between complete requests, never a timed request. Missing/invalid evidence, expiry or release failure blocks scoring. A crash or wrong output is a correctness failure, not a discarded outlier.

**Offline proof:** `metal_gate.py selftest` accepts a valid CPU and GPU fixture and rejects every missing field, malformed/negative/nonfinite metric, refused admission, RAM unknown/pressure, mismatched ID or PID, zero attributed work, expiry, dirty release and load breach. Simulate errors after claim and cancellation: exactly one release attempt for a known active lease, no work after refusal. Keep all monitoring, compilation, hashing and log serialization outside timed spans. No clock correction or claim overhead subtraction.

- [ ] **First GPU measurement: the actual round trip.** Add `tests/bench_olmoe_metal` using `$(METALXX)` and the `metal-test` frameworks. Use a trivial runtime MSL kernel that increments a shared uint, one queue, no spinner. After 32 warmups, time 256 iterations each of one dispatch, 256 dependent dispatches with buffer barriers in one encoder, and 16 separate commit/waits. Check final counters, completed status and timestamps. Record median/p95 of encode, commit→completion, GPU start→end and total including pool drain; separately record first cold submit. Do not multiply an MLX boundary by a Metal latency.

```bash
"$MK" -C c tests/bench_olmoe_metal
c/tests/bench_olmoe_metal submit --out "$R/submit.json"
c/tests/bench_olmoe_metal stream --out "$R/stream.json"
c/tests/bench_olmoe_metal kernel --out "$R/kernel.json"
```

`stream` (built) is an ungated reference: pre-touched shared read-only buffers larger than cache, vector loads reduced to checksums validated on the host, one CB per sample, 8 warmups and 32 samples per volume. A reduction is not a hard bandwidth ceiling or a production kernel. Run `submit` first and stop on failure; if the window is short, prioritize `kernel` over `stream`.

`kernel` decides feasibility, **not** an upper or lower bound. Link the backend object used by `metal-test`. Register 16 KiB-aligned synthetic slabs with `coli_metal_register`; run `coli_metal_moe_block`, `nb=64`, one row per expert. `fmt=1` reads 402.65 MB of int8 via signed `char4`, `fmt=5` reads 805.31 MB of BF16 via raw `ushort` [C]. Rotate four int8 slabs, unregister/drain before freeing, then two BF16 slabs (peak ~1.6 GB). For each format use 8 warmups and 32 blocks, weight bytes actually touched ÷ `coli_metal_moe_kernel_time()` delta in seconds (`GPUEndTime − GPUStartTime` [C]). Require return 1, correct fixture checksums, finite output, positive timestamps and zero fallback in `coli_metal_moe_counts`. If `nb=64` is refused, report the largest valid size and rescale bytes; do not assume the smaller working set predicts full-chain speed. Expert shape, reuse and dispatch mix differ from production.

Pass for `submit`: zero status errors, warm single round trip ≤0.40 ms median and ≤0.80 ms p95, dependent chain ≤1.0 ms median. Verdict for `kernel`, per prompt, with `r8` and `r16` the int8 and BF16 median rates, byte counts from "Why these gates" (`kv` = 131,072 B × mean T), and `o` the measured single-round-trip median plus 0.35 ms for the non-read kernels [E]:

```text
r8,r16 in bytes/s; o = (round_trip_ms + 0.35) / 1000 seconds
predicted tok/s = 1 / (807,403,520 / r8 + (747,110,400 + kv) / r16 + o)
q = min(predicted_short / 120.77, predicted_long / 112.00)
q ≥ 1.00          proceed
0.90 ≤ q < 1.00   proceed; record the estimated shortfall and notify the owner before M1
q < 0.90          repeat once in a second clean window; if still below, stop and report both estimates
```

A `submit` miss stops M0 independently. If the two `kernel` trials straddle 0.90, report uncertainty and ask rather than selecting the faster trial. The owner decides whether M3 can proceed after a stop. A pass is not parity; M3 measures real kernels.

### Why these gates

[X] 2,080 synchronous dense calls / 32 generated tokens, 0.581401 s at the boundary **including compute and copies**: ~0.28 ms/call, ~18.2 ms per forward [E]. [G] cites ~5 ms per submit elsewhere, while the header mentions ~150 µs. At the former rate 16 waits alone cost ~80 ms [E]. Neither is a local Metal measurement. [A] implies **8.28/8.93 ms** per generated token [E].

The one-read model [E], omitting embedding lookup, norms, scratch and writes, assumes no persistent cross-token cache hits. It is a sizing model, not a hardware counter:

```text
BF16 q/k/v/o + router = L*(4*D*D + E*D)*2       =   541,065,216 B
selected I8 + scales  = L*K*(3*D*I + 4*(2*I+D)) =   807,403,520 B
BF16 head             = V*D*2                    =   206,045,184 B
float16 KV read       = 2*L*D*2*T                =       131,072 B per position
mean T over 127 decode calls = prompt + 64        = 107 / 1091
aggregate             = 1.569 / 1.698 GB per token → 189 / 190 GB/s at parity with no other time
```

Expanding projections and head to F32 raises the pre-KV subtotal from 1.555 to 2.302 GB [E]. Keep BF16 storage. FP32 KV would read 262,144 B per position, 1.583 / 1.841 GB per token, so the long prompt would need 206 GB/s where the short one needs 191. Float16 KV removes that gap, so it is the device format (M2); [U] already defaults OLMoE to it. The opening estimate comes from oMLX itself [A]: if MLX keeps KV in 16 bits and its q8 experts cost 8.5 bits per weight (both unverified), it reads 1.617 / 1.746 GB per token, which at its measured rates is 195.3 / 195.5 GB/s all-in. The same all-in rate on this plan's bytes gives 124 / 115 tok/s. With `o` ms of non-read time per token, parity needs a kernel read rate of 199 GB/s at `o`=0.40 and 208 GB/s at `o`=0.75; 0.9× needs 178 and 185. No engineering margin from “fits in RAM.”

| What parity requires [E], ms per token, all layers combined, at 208 GB/s; rows rounded | Short | Long |
|---|---:|---:|
| Queue/wake, logit copy, counters, sample, emit and commit; encoding is done ahead while the GPU runs (M4) | 0.40 | 0.40 |
| Dense qkv/o and router projection | 2.60 | 2.61 |
| Norms, RoPE, append, selection, residuals and barriers | 0.35 | 0.35 |
| Causal float16 KV read and attention | 0.07 | 0.69 |
| Selected gate/up, SwiGLU, down and weighted sum | 3.88 | 3.89 |
| Last norm and vocabulary readout | 0.99 | 0.99 |
| Total / deadline | 8.29 / 8.28 | 8.93 / 8.93 |

Measure groups via device counters where supported, otherwise differential full-chain microbenchmarks with the same buffers. Never time phases by adding waits in production. GPU execution is contained in host wait, not additive to it. The table has no slack: each extra 0.1 ms per token costs about 1.2% of decode rate.

## M1 — Make the Metal test gate reliable and bind the build correctly

**Files:** `c/Makefile:474–486,564–575,647–652,719–742`, `c/backend_metal.mm`, `c/backend_metal.h`, `c/tests/test_backend_metal.mm`.

- [ ] **Reject false greens.** Today `main` in `test_backend_metal.mm:652` reports *skipping* with exit 0 for every `coli_metal_init()` failure, including MSL compilation. Separate device absence from compile/queue/PSO failure. On a device require a non-nil queue, library, function and PSO; report the failed name/`NSError`, unwind partial state and return failure. Add `COLI_METAL_REQUIRED=1` to make no-device a failure for this gate. Test a deliberately invalid library via a test-build-only compiler input, not an invalid production shader. Assert one failure, no “ok”, then successful initialization in the same process. `coli_metal_matmul` currently copies `by` after wait without checking status and publishes unchecked wraps. Check allocations before publication, require `MTLCommandBufferStatusCompleted` before copy; fault leaves destination canary and tensor counts unchanged. Test nil allocation and failed completion with test-target-only injection.
- [ ] **Leave GLM's kernels alone; do not inherit their defects.** `a_rope` reads interleaved `2*j,2*j+1` and writes `j,half+j` in place with no cross-lane read/write boundary. It works today because the 32 lanes of a SIMD group run in lockstep, it is the wrong transform for OLMoE, and there is no GLM checkpoint under `c/` in this checkout to validate a change against [C]. So this plan does not edit it: OLMoE gets its own disjoint pair kernel in M3, and the hazard is recorded in `docs/metal.md` at release. Do not copy `encode_attn_projections`’ ignored `bind_gemv` failures or its CPU `memcpy` into reused norm scratch while encoding multiple layers: use immutable per-layer offsets and propagate every encoder error. Avoid `resolve`’s start-only span check and `coli_metal_register`’s silent failure by allocating directly in M2. Do not opt into untracked hazards or spin.
- [ ] **Relink when switching modes without cleaning.** Retain the integrated rule’s existing prerequisites and `NOCUDA_*` flags; append `$(METAL_OBJ) .build-config` and the guarded header dependencies, and link the object. Make `backend_metal.o`, test and bench depend on the shader include when introduced. `METALXX` does not inherit CFLAGS: compile OLMoE host entrypoints in the Metal object, and guard the **C caller** with `#ifdef COLI_METAL`. No unconditional Objective-C imports in C. Keep the serve-control fixture’s `-DCOLI_METAL` filter.
On Darwin with Make 3.81 only, replace the ignored `$(file …)` write with a recipe that exports `BUILD_CONFIG` as data, writes `printf '%s\n' "$$BUILD_CONFIG"` to a same-directory private temporary file and atomically renames it on change; fail on write error. Preserve the ≥4 and Windows paths (#478 [C]). Verify the stamp contains `METAL=$m` on each toggle. Do not install a new Make or rely on a clean build to hide stale linkage.

```make
olmoe$(EXE): $(METAL_OBJ) .build-config
# Replace the original recipe, retaining its original source prerequisites:
	$(CC) $(NOCUDA_CFLAGS) olmoe.c $(METAL_OBJ) -o olmoe$(EXE) $(NOCUDA_LDFLAGS)
```

```bash
kernels() { COLI_METAL_REQUIRED=1 "$MK" -C c metal-test 2>&1 | tee "$R/kernels.log"; grep -Fx 'metal backend tests: ok' "$R/kernels.log"; }
kernels
for m in 0 1 0; do
  "$MK" -C c METAL=$m olmoe
  grep -F "METAL=$m" c/.build-config
  otool -L c/olmoe > "$R/link-$m"
  if ((m)); then grep -F Metal.framework "$R/link-$m"; else ! grep -E 'Metal.framework|Foundation.framework|libmlx|libvulkan' "$R/link-$m" || exit 1; fi
done
"$PY" -m unittest discover -s c/tests -p test_makefile_cuda_scope.py
```

Pass: zero legacy failures/skips on the target Mac for Metal, both CPU binaries free of GPU dependencies, correct Metal linkage, zero CUDA-scope failures (platform skips recorded separately). Stop on any stale binary or missing test sentinel. These are correctness/build gates, not A/B results.

## M2 — Prove residency without a second model

**Files:** `c/backend_metal.{h,mm}`, new `c/olmoe_metal_chain.h`, `c/olmoe.c:model_init/load_expert_merged`, `c/Makefile`, extend `c/tests/olmoe_metal_driver.c`, new `c/tests/check_olmoe_metal.py`.

- [ ] **Define a narrow ABI.** Add the following under the existing `extern "C"`. `create` is construction-only; `map` exposes checked, writable shared storage only until `seal`; `-1` means global. The context owns all mappings; destroy after draining the last CB, before shutdown. No raw Metal handle in C. Only enable production dispatch in M4.

```c
typedef struct ColiMetalOlmoe ColiMetalOlmoe;
typedef enum { OM_EMBED, OM_HEAD, OM_FINAL, OM_QKV, OM_O, OM_GATE,
               OM_NORMS, OM_EXPERT, OM_SCALE, OM_CS } OmPart;
typedef struct { const int32_t *route; const float *raw; int stride_rows; } OmBooks;
ColiMetalOlmoe *coli_metal_olmoe_create(int ctx, int slots, float eps, int norm_topk);
void *coli_metal_olmoe_map(ColiMetalOlmoe *p, OmPart part, int layer, size_t exact_bytes);
int coli_metal_olmoe_seal(ColiMetalOlmoe *p);
int coli_metal_olmoe_forward(ColiMetalOlmoe *p, int slot, const int *ids, int n, int pb,
                              float *logits, OmBooks *books);
void coli_metal_olmoe_destroy(ColiMetalOlmoe *p);
```

Use `1=success, 0=failure`, NULL on construction/map failure. `slots` sizes the KV buffers; the engine always passes `slots=1, slot=0`, and `forward` refuses `slot≥slots`. `books` is borrowed until next forward; indices `[layer][stride_rows][K or E]`. Use `stride_rows=ctx` for all chunks’ books, offset by the row **within the call**. `model_init` already calls `load_cfg` and `st_init`; pass the validated context limit into it from `main` (SERVE/CHAT `ctx_cap`, ref/PPL `nfull`) and call `om_load(Model*,int ctx)` after indexing, before `load_t`. Check every dimension, including KV heads, before sizing; `size_t` checked products, `maxBufferLength`, remaining `recommendedMaxWorkingSetSize`, device width 32 and PSO thread limits before READY. Refuse unknown shape/dtype, missing matrices and invalid scale length before reads. `st.h` collapses I8/U8 to code 3: require the merged signed-byte contract, not an affine q8 import. Check rank, shape, numel **and** nbytes. Do not reinterpret `load_t` F32 as BF16.

| Binding [M/C], proposed packing [E] | Per context or layer, contiguous rows |
|---|---|
| `OM_EMBED`, `OM_HEAD`, `OM_FINAL`, `OM_CS` | Global separate `ushort[V,D]`, `ushort[V,D]`, `float[D]`, `float2[ctx,64]` cosine/sine table from CPU `rope_head` formula. |
| `OM_QKV`, `OM_O`, `OM_GATE`, `OM_NORMS` | Per layer `ushort[3,D,D]` in Q,K,V order, `ushort[D,D]`, `ushort[E,D]`, `float[4,D]` in input, q-norm, k-norm, post order. |
| `OM_EXPERT` | One shared MTLBuffer per layer, **402,653,184 B**. `char[E,6291456]`, offset `e*6291456 + {0,2097152,4194304}` bytes: G[I,D], U[I,D], Down[D,I]. |
| `OM_SCALE` | Per layer `float[E,4096]`; row-scale offsets `e*4096 + {0,1024,2048}` in **floats**, lengths I,I,D. |
| KV | Per layer tracked `half[slots,2,H,ctx,d]`, index `((((slot*2+kind)*H+h)*ctx+t)*d+j)`; K then V, IEEE float16, clamped to ±65504 before conversion. 512 MiB per slot at max context; one slot here. The slot index is layout only, so a second sequence later needs no reformat: no batching, scheduler or protocol change in this plan. Never mirrored into host `m->K/V`. |

- [ ] **Load directly.** `om_load` calls `st_read_raw_cap` into BF16 destinations, `st_read_f32_cap` into norms. For each expert, point a zeroed temporary `Slot.g`/`.gs` at its two destination slices, derive `u,d,us,ds` as in `slot_ensure_allocated`, and call `load_expert_merged` with its existing exact-size guards. Never free interior addresses or enter `expert_get`. No `malloc` then `newBufferWithBytes`, bindless address tables, stale LRU slots, registration or copy fallback. Unlike host no-copy wrapping (16 KiB base **and** length [G]), Metal owns these buffers. `seal` verifies all mappings and freezes weights. Retain only route history and counters on C side. Fixed weights including expanded norms plus one slot of full KV ≈7.950 GB before scratch [E].
- [ ] **Prove loading.** Driver follows `c/tests/test_olmoe_serve_control.c`’s renamed-main inclusion; build with `NOCUDA_*`, `.build-config` and the Metal object only for `METAL=1`. `check_olmoe_metal.py` accepts the subcommands used below; read `$SNAP`, `$R`, `$OLD`, `$BF`, `$Q8` from environment. For `load`, compare first/last row bytes of every mapped component to independent shard slices and expanded norms, test bad descriptor/short scale/oversize/failed allocation without altering real shards, and destroy/recreate twice. Measure `currentAllocatedSize` deltas and peak RSS separately, not their sum.

```bash
"$MK" -C c METAL=1 tests/olmoe_metal_driver
check() { "$PY" c/tests/check_olmoe_metal.py "$@"; }
check load
```

Pass: 1,024 resident experts, zero mismatches, zero cache misses after sealing, no duplicate F32 trunk, peak incremental Metal allocation ≤10 GiB including reserved scratch, startup ≤15 s warm filesystem and ≤16 MiB retained growth after teardown/reinit. All negative cases must refuse. Stop if the largest layer cannot bind, working set is unsafe or loading silently copies. No estimates from `coli_metal_stats` alone: it counts generic tensors, not these buffers.

## M3 — Get the expensive operations and the exact math right

**Files:** `c/backend_metal.mm`, `c/olmoe_metal_kernels.inc`, `c/Makefile`, `c/tests/test_backend_metal.mm`, `c/tests/bench_olmoe_metal.mm`. Keep private encoders accessible to tests via a private included implementation or a test-build-only adapter, never a second shader copy.

**Binding convention [E]:** each new kernel uses its listed arguments as buffers starting at 0 in order, then `constant OmArgs&` via `setBytes` at the next index. `OmArgs={uint32_t n,pb,ctx,in_dim,out_dim,layer,book_row,norm_topk; float eps; uint32_t slot,pad[2];}` (48 bytes; host static assert). Bind per-layer buffers directly; use byte offsets for sliced norm/route planes. `book_row` is the call-local chunk start; bind books at that row so shaders use local `s`. Tracked buffers, one serial compute encoder, `memoryBarrierWithScope:MTLBarrierScopeBuffers` at producer→consumer and scratch-reuse edges. No CPU rewriting constant buffers in flight. Disable unsafe fast math for the new library, explicitly check nonfinites via exponent bits; compile pipelines once, not per request.

- [ ] **Run the shape kill test first.** New `om_bf_mv(W,X,Y)` for qkv, o, gate and head. Use the raw `ushort` expansion already in `moe_gemv`’s **expert-only fmt=5** branch [G]: `as_type<float>(uint(w)<<16)`. `mm_gemv`, `fmt_bytes`, `coli_metal_matmul` and `coli_metal_gemm` do **not** provide dense BF16. Do not just allow format 5 there: wrong width/scale. Use four 32-lane SIMD groups per 128-thread group, one output per SIMD group, vector loads of eight values per lane per iteration, FP32 accumulation and `simd_sum`, lane 0 store. Grid `ceil(n*out_dim/4)` groups; `Y[s,o]`, qkv row `[Q|K|V]`.
- [ ] **Routed GEMV.** New `om_gu_mv(W,scale,route,N,A)` and `om_down_mv(W,scale,route,A,B)` reuse the signed `char4` dot pattern from `moe_gemv` fmt=1, not `moe_submit`. Same mapping with `n*K` rows. Direct expert offset, no host packing. Fuse gate/up for each `(p,i)`; apply separate scales **after** reductions. `om_join(B,weight,X)` owns `(s,j)`. The oracle and indexing are:

```text
p = s*K + kk; e = route[p]
g = dot(float(G[e,i,:]), N[s,:]) * gs[e,i]
u = dot(float(U[e,i,:]), N[s,:]) * us[e,i]
A[p,i] = (g / (1 + exp(-g))) * u
B[p,j] = dot(float(Down[e,j,:]), A[p,:]) * ds[e,j]
sum = 0; for kk in ascending [0,K): sum += weight[s*K+kk] * B[s*K+kk,j]
X[s,j] += sum
```

No atomic floating-point scatter; do not add directly into the residual inside the loop. `moe_silu` is a valid unfused reference, not needed in the fused kernel. `run_om_mv`/`run_om_expert` use signed extremes, distinct scales, expert 0/63, reversed ranks and repeated experts across tokens, S=1,3,43. Check finite values before error reductions, BF16 expansion exact, each dot error ≤`1e-4*max(1,sum(abs(terms)))` after scaling, joined bounded fixture max absolute ≤`1e-4`. Benchmark actual widths and all layers with varying routes, not one hot matrix.

```bash
kernels
"$MK" -C c tests/bench_olmoe_metal
c/tests/bench_olmoe_metal projections --out "$R/projections.json"
```

For `projections` encode all qkv/o/router, selected experts and head over distinct layer weights in one CB, including actual bindings, PSO switches and barriers. Validate checksums. Record host encode, GPU and end-to-end medians separately. Warm GPU median ≤7.45 ms: proceed; (7.45,8.35] ms: proceed with expected shortfall recorded; above that try a second vector width and confirm the selected width in a fresh window. Stop this layout if still above 8.35 ms. Do not implement a CPU split.

**Screen TTFT early.** Before committing to the full M5 schedule, prototype one reusable M5 dense tile and one signed gate/up tile in the same shader source. Run `kernels` and `c/tests/bench_olmoe_metal tiles --out "$R/tiles.json"` after rebuilding the bench. Use 43/1,027 rows, balanced and skewed expert counts, 8 warmups and 32 samples; count useful FLOPs only, and report padded work separately. Compare projected layer totals with M5's 14/90 and 52/265 ms budgets, not a peak chip rating. If even the balanced estimate misses, try a smaller row tile once and report the residual before expanding the grouped path. This guides tile choice, not a TTFT verdict; real histograms and caller time decide in M5.

- [ ] **Norm, position and attention.** `om_embed(ids,embed,X)` gathers only valid IDs. Reuse `a_add` for attention residual. Reuse `a_rmsnorm` in-place for last row, and its reduction for new out-of-place `om_norm(X,w,N)` so residual survives. `om_qknorm(QKV,norms)` handles two groups per row, one per **whole D-vector**, 256 threads and separate weights. RMS = `x*rsqrt(sum(x*x)/D+eps)*w`. `om_rope_store(QKV,cs,KV)` owns one `(s,h,j<64)` pair, reads both halves before writing, rotates Q and K at `t=pb+s` as `(a*c-b*sn,b*c+a*sn)` for `a=v[j], b=v[j+64]`; clamp to ±65504 and store rotated K and unrotated V as `half` in both corresponding cache lanes of the bound slot. Barrier before attention. No GLM MLA, no partial/interleaved RoPE.
- [ ] **New `om_mha(QKV,KV,C)`**: one SIMD group per `(s,h)` with four floats/lane for reference. Stream only `0..pb+s`, score `simd_sum(dot(q4,k4))/sqrt(128)`. K and V are widened from `half` on load; accumulation stays FP32. For decode parallelize across 128-key tiles with `om_mha_part(QKV,KV,P)` then `om_mha_merge(P,C)`; `P[H,ceil(ctx/128),130]` stores max, denominator and 128 numerators per tile. Reduce using the same recurrence below; never read padded/future values. Use `C[n,D]` for O. `run_om_attn` compares against an independent double reference, distinct Q/K weights and head magnitudes, poisoned future KV, pb=0,37,127,128,1026,4095 with legal n, S=1,3,43 and split versus unsplit prompts. Check unmodified prefix and adjacent layer canaries. The double reference reads K and V through `kv16_to(kv16_from(x))`, and the stored device bits must equal `kv16_from` exactly for halfway, subnormal, ±65504 and overflow inputs; if the shader's conversion differs, port `kv16_round_bits` from [U] rather than accept it. With a test-only `slots=2` context, two interleaved sequences must each match their solo run bit for bit, with the canaries between slots intact. Max absolute norm/RoPE/attention error on bounded inputs ≤`1e-4`, masked leakage 0. Decode-only KV median at T=1091 for all layers ≤0.85 ms GPU.

```text
start m=-inf, z=0, acc=0
m2=max(m,score); a=exp(m-m2); b=exp(score-m2)
acc=a*acc+b*value; z=a*z+b; m=m2; output=acc/z
merge: M=max(tile.m); output=sum(exp(tile.m-M)*tile.acc)/sum(exp(tile.m-M)*tile.z)
```

- [ ] **New `om_route(raw,route,weight,fault)`**: project with BF16 gate to untouched `raw[n,64]`. One SIMD group per row, two experts/lane. Subtract max, exponentiate, divide by sum over **all 64**, select eight distinct probabilities descending, lowest ID on ties (reuse `r_top8_par`’s blocked shuffle comparison only). No sigmoid, bias, top-p, extra scale or default renormalization. Divide selected weights by their sum only if `norm_topk`. Reject any nonfinite row before indexing: set shared atomic fault, write bounded `id=kk, weight=0` so subsequent dispatches stay safe, refuse the frame on completion. Do not reuse GLM’s `r_router` or unchecked `sg[best]` sentinel path. `run_om_route`: all equal → IDs 0…7, weights 1/64 (1/8 when normalized); test tied cutoff, mass at ID 63, extreme finite, NaN and infinities. Require exact IDs, ≤`1e-6` probability error and all bad rows faulted.

```bash
kernels
"$MK" -C c tests/bench_olmoe_metal
c/tests/bench_olmoe_metal attention --out "$R/attention.json"
```

Run `kernels` for each arithmetic checkbox. Stop on any mismatch, unsafe index, missing real dispatch or attention budget miss; vary tile length 64/128/256 before rejecting the attention schedule.

## M4 — One complete forward, observable in every engine mode

**Files:** `c/olmoe.c`, `c/olmoe_metal_chain.h`, `c/backend_metal.{h,mm}`, the engine driver/checker, `reports/mlx-olmoe-ab/{ab_bench,metal_gate}.py`.

- [ ] **Select once.** Only `METAL=1` plus exact `COLI_METAL=1` activates the chain. Unset/0 stays CPU, even when linked. Explicit request in a CPU binary, conflicting `NOGPU`, PILOT/HOT enabled, unsupported geometry, non-8-bit format, `cap<64`, unsupported device, unsafe memory or load failure: diagnostic and nonzero exit **before READY**. Default cap is 16 [C]; require explicit `64`, do not secretly enlarge a user budget. At ≥64 load exactly 64/layer. Never silently mix in an LRU miss. CPU cap 8 and 64 remain supported. IDOT is CPU-only; log FP32 activations on Metal. KV is float16 on Metal whatever `KV16` says; log that too. No spin or untracked override for this context.
- [ ] **Allocate once before READY.** Add `Model.metal` under the build guard. Factor common routing initialization/history out of `model_init`; call `om_load` instead of `load_t`, slot allocation and pilot startup for GPU. Use `om_prepare_kv` at the four KV allocation sites (`generate`, `tf_nll`, `run_chat`, SERVE in `main`), preserving CPU allocations and logical `m->max_t`; allocate Metal KV once at the validated context bound. Ref modes must check lengths against 4096 before forwarding. `om_close` on every normal return, including PPL; never save hot pins on the resident path. Keep `rt_save` mode rules. Reject invalid token IDs, `n≤0`, `pb<0`, nonzero `pb!=kv_len`, or `n>max_t-pb` before dispatch. `pb=0` starts a new logical sequence; stale tail is never read.
- [ ] **Encode `om_encode_layer` without waits.** Use a per-model scratch capacity `Bmax=min(ctx,1152)`; `float X,N,C,O[n,D]`, `QKV[n,3D]`, `A[n*K,I]`, `B[n*K,D]`, `weight[n,K]`, global `raw[L,ctx,E]`, `route[L,ctx,K]`, `uint ids[n]`, atomic fault and `float logits[V]`. Allocate for capacity, index by live rows. No allocation inside the layer loop. First path uses M3 matvec grids for multiple rows too; correctness bridge only. Use bounded small prompt chunks (32 rows) until M5, never a host layer call. Final schedule:

```text
step → om_step: validate; allocate falloc(V) once for caller-owned result
for c0 = 0; c0 < S; c0 += n:
  n=min(capacity,S-c0); pb=pos_base+c0; book_row=c0
  stage ids[c0:c0+n]; clear fault; create CB and serial encoder; om_embed
  for l = 0..15:
    om_norm → qkv → om_qknorm → om_rope_store → causal MHA → o → a_add(X,O)
    om_norm → gate → om_route → gu → down → om_join
  if c0+n == S: a_rmsnorm(X[n-1]) → om_bf_mv(head,X[n-1],logits)
  endEncoding; commit
  if c0+n == S and pb+n < ctx: encode the buffer for (n=1, pb+n) now, uncommitted, while the GPU runs
  waitUntilCompleted; check status, fault, valid outputs
publish once after all chunks: copy logits; apply books; append ids to hist; kv_len=pos_base+S
```

One CB, **one commit and one wait per decode**, no shared scratch changes until completion. Only final row gets a head; copy 201,216 B to caller-owned `float*` so existing `free`, `pick_tok`, greedy scan and `tf_nll` work unchanged. No GPU argmax in this version. Validate finite logits. Details of pre-encoding and fault handling follow.

**Pre-encoding.** One decode forward differs from the next only in the token ID, which `om_embed` reads from the `ids` buffer at execution time, and in `pb`, which is known. So the next buffer is encoded while the current one runs, and committed as soon as the host has sampled and written the ID. If the next call is not exactly `(n=1, pb=kv_len)` on the same slot, drop the held buffer uncommitted and encode afresh; dropping costs no GPU time. A fault drops it too. `OLM_METAL_PREENCODE=0` encodes synchronously and must give bit-identical logits. Count `pre_used` and `pre_dropped`.

**Faults: one retry on the device, then fail loudly.** The context keeps `hist`, the token IDs of the live sequence (at most `ctx` ints), reset when `pb=0`. There is no host KV mirror, but `hist` is enough to rebuild one. A failed completion, a device fault flag or nonfinite logits for a call `(ids, n, pb)` is retried once per request: replay `hist[0:pb]` followed by `ids` from position 0 through the normal chunked prefill, which overwrites every KV row the failed buffer may have touched, and return the last row's logits. Publish books and counters only for rows at or after `pb`, so route history is counted once. Encoder, binding and allocation errors before commit are programming errors and are not retried. On a second failure in the same request, or a failed replay: invalidate the context, write phase/layer/position/error to stderr; SERVE emits one `ERROR <id> METAL_FAILED`, flushes and terminates nonzero; other modes terminate nonzero. No `DONE`, stale token or CPU continuation, ever. A replay builds KV through the prefill kernels rather than the decode kernels, so later tokens are valid but not guaranteed bit-identical to an uninterrupted run, and it costs one prefill of the sequence so far, which is the slow bridge prefill until M5. Count `retries`; a timed sample with a retry is reported and excluded from gates. Inject failure before commit, after a completed append, and twice in one request in test builds.

- [ ] **Publish books and telemetry.** After success replay raw gate EMA with CPU’s zero-initialization rule in layer/token order and call `record_routes` once per row in original rank order, respecting frozen heatmaps. Retain history loading and `COLI_USAGE`; no disk prediction is needed. Count `S*L*K` resident hits, zero demand misses; advance `token_count`, `freq_token_count`, `kv_len` once, never in both branches. `serve_hwinfo`/`serve_tiers_emap` must report unified resident GPU experts without traversing null slots or double-counting RAM. Preserve binary framing, STOP/CANCEL polling, `serve_one` not stepping the final token, chat stepping it and `/reset`. Under `OLM_METAL_STATS=1` print **stderr** counters per request (pre/post snapshots, no per-token log flush): backend, rows, layer passes, prefill/decode CBs, waits, CPU layers, resident bytes, load time, GPU/encode/wall time, host serial time from completion to the next commit, `pre_used`, `pre_dropped`, retries, faults. Use `@autoreleasepool` per frame.

```bash
"$MK" -C c METAL=1 olmoe tests/olmoe_metal_driver
cp c/olmoe "$R/metal"
check modes
check state
check fault
check logits --fixture c/ref_olmoe_real.json
check logits --workloads "$OLD" --tokens 128
check ppl
```

`modes`: both binaries, flags off/on, cap 8/63/64, invalid bits, PILOT, HOT, NOGPU and missing device. CPU-off versus CPU-control outputs byte-identical at cap 8 and 64; every refusal nonzero with zero READY. `state`: two requests long→short, chat append/reset, teacher-forced PPL, SERVE stop/cancel at ACCEPT and DATA, context exactly full then overflow, fresh-process comparison, seeded history. Require zero extra frames, leaked positions or counter discrepancies, one active GPU context, finite NLL, no fallback. A held pre-encoded buffer dropped by STOP, CANCEL, `/reset` or a new request changes nothing: KV length, counters and history match `OLM_METAL_PREENCODE=0`.

`fault`: precommit allocation/binding/encoder errors terminate with zero retries. One injected postcommit failure recovers with `retries=1`, no duplicate or missing DATA and forced logits within 0.05 of control. A second fault or failed replay terminates. Every terminal case during a request requires one SERVE error, no further DATA or DONE, nonzero exit and no reuse. `logits` and `ppl`: apply the numerical gate below on the fixture, both workloads and the four perplexity files. Stop on any failure.

### Common A/B proof (M4 onward)

- [ ] **Add `--metal-windows` to `ab_bench.py` without changing default behavior.** Validate stage and allowed arms before constructing any arm. For `cpu`, `decode`, `prefill`, `offline`: C and in-process MLX q8 only. For `final`: C and isolated oMLX only; load the local q8 tokenizer, not a third resident model. For `ahead`: same-binary off/on comparison below. Render the recorded workloads identically. Adapt `run_arm` and summary loops to the selected arms; no unconditional `MLXArm` or `p["mlx"]` in `final`. Run BF16 separately after freeing timed models, never while another model is submitting. Require normal RAM before and after loading the intended set and each window; record RSS, Metal allocation, swap delta and pressure. If the set is unsafe, stop; sequential standalone runs are not paired evidence.

**One window per active arm, outside caller timestamps.** Separate startup, token-count checks, warmups, measured requests and oracle work; no nested leases. MLX uses `gpu_window(os.getpid(),…)` and synchronizes before release. Provide a benchmark-only inherited control pipe for the C submitter: it self-claims before Metal initialization or each request, acknowledges readiness, then waits for normal `SUBMIT`; after execution it drains, releases and acknowledges completion before the harness advances. No changes to SERVE stdout or default binaries' dependencies. Match `col.proc.pid` and process start time. Classify a load that allocates but submits no work as host setup, never GPU timing. Require an equivalent self-lease/evidence mechanism on an approved HTTP worker; a client-supplied PID by itself proves nothing. Missing support → no `final`. Never claim from the HTTP client. Record claim-to-request delay and fixed 0.5 s inter-arm sleeps [A]; no extra warmup for one arm.

**Freeze before timing.** Write a private manifest with run ID, stage, ordered arms/rounds, binary, harness, toolchain, checkpoint shards, tokenizer, prompt IDs, sampling and effective flags (allowlist only), versions, power mode and starting pressure. Link every record by run, prompt, arm, round, request and lease (CPU: admission record). Write completed records incrementally; reject duplicates, missing arms, reused leases or changed inputs. Save raw client timestamps and per-request counters, not just medians. Never pool stages or reruns. `metal_gate.py selftest` must reject each mismatch, a swapped ratio, invalid token evidence and every forbidden endpoint case in M6 without opening a socket.

```bash
ab() { # tag, binary, enable, pairs, then optional harness arguments
  local tag=$1 bin=$2 on=$3 pairs=$4; shift 4
  local run
  run=$(mktemp -d "$R/$tag.XXXXXX")
  uptime | tee "$run/before"
  env -u NOGPU -u COLI_USAGE -u ROUTE_TRACE -u KV16 -u IDOT COLI_METAL="$on" OLM_METAL_STATS=1 PILOT=0 HOT=0 \
    "$PY" "$AB/ab_bench.py" --engine "$bin" --colibri-model "$SNAP" --cap 64 \
    --mlx-model "$Q8" --long-doc "$DOC" --long-tokens 1000 --max-tokens 128 \
    --warmup 2 --pairs "$pairs" --metal-windows --stage "$tag" --out "$run/data" "$@"
  uptime | tee "$run/after"
  "$PY" "$AB/metal_gate.py" score "$run/data" --stage "$tag" --reference "$OLD" --controls "$R"
}
unset IDOT
ab cpu "$R/cpu" 0 3
ab decode "$R/metal" 1 3
```

CPU timing records `admit` only for C; MLX still needs its own lease. `score` verifies the exact prompts, 43/1,027 IDs, 128 emitted tokens per measured arm, deterministic within-arm output and backend identity. For standard Metal require 127 decode CBs and waits, 16 layers per chunk, zero CPU layers, `retries=0`, `pre_used≥126` and `pre_dropped≤1` per request. Any retry invalidates the entire comparison, not just that sample. Score harness `decode_tok_s` and `ttft_s`, never `DONE`, `Speed:` or server-side throughput. Under `--controls`, record the exact accepted `cpu` and `decode` manifest paths and hashes for M4 and M5 respectively. Require matching inputs and conditions except for the declared engine change; no newest/best-run selection.

**M4 pass:** ≥80/75 tok/s and ≥2× post-fix CPU on each. These three-pair medians are engineering screens, not parity. TTFT is recorded, not gated: the bridge prefill re-reads an expert for every routed row, about 58 / 1,385 GB or 0.3 / 7.1 s at 195 GB/s [E]. Separate tokenizer, submit-to-first-GPU, prefill, sample and first DATA delivery costs to find short-prompt overhead. Stop if still below a decode gate after one profile-guided change.

## M5 — Replace repeated matvec prefill with real grouped GEMMs

**Files:** `c/olmoe_metal_kernels.inc`, `c/backend_metal.mm`, `c/tests/test_backend_metal.mm`, `c/tests/bench_olmoe_metal.mm`, `c/tests/check_olmoe_metal.py`.

- [ ] **Dense tiles.** For `n>1` use new `om_bf_mm(W,X,Y)` at qkv/o/gate; one 128-thread group per 32-row × 32-output tile, four SIMD groups each owning a 16×16 quadrant via 8×8 SIMD-group matrix multiply-accumulates. Stage K in strips of 16, coalesced loads, transpose `[out,in]` logically, FP32 expansion/accumulators, zero invalid lanes and predicate only stores, all threads reach barriers. Grid `(ceil(O/32),ceil(n/32))`. Keep head as one GEMV. Test row counts 2,31,32,33,43,1027 and full capacity, stride/canaries and the same M3 dot tolerance. Do not call `coli_metal_gemm`: it dispatches `mm_gemv` over rows and fences on host.
- [ ] **Build ragged jobs entirely on device.** New `om_bins(route,start,rows,jobs,job_count)` initially one group of 64 threads, one per expert; each counts matching `p` over `n*K`, scans counts with barriers, then writes matching `p` in increasing order to its reserved interval. `start[65]` exclusive offsets, `rows[8*n]` original route numbers, `jobs[ceil(8*n/32)+64]` as `uint2(e,first_packed_row)`. Prefix-sum `ceil(count[e]/32)` to assign jobs; publish total. No host count read. Overdispatch the bounded job dimension and uniformly return for `job>=job_count`. No per-expert padding to `n` rows. `run_om_bins`: all tokens choose the same eight, ragged, empty experts, last expert and one-row tail. Require `start[64]=8*n`, exact permutation, expert/key match, unique ownership and zero out-of-range writes.
- [ ] **New `om_gu_mm` and `om_down_mm`**: bindings `W,scale,rows,start,jobs,job_count,input,output` then args. Use the same tile geometry, each tile restricted to one expert, zero beyond `start[e+1]`. Gather N by `rows[r]/8`, store fused A by packed `r`; down reads packed A and writes B by original `p=rows[r]`. Apply scales after FP32 accumulation, then `om_join` unchanged. Test against direct M3 grids and an independent CPU computation with randomized signed rows; join in `kk` order including unequal weights. `run_om_grouped` max abs ≤`1e-4` for bounded fixture, all canaries intact. No host repack or per-expert submit.
- [ ] **Tile causal prefill attention.** `om_mha_prefill(QKV,KV,C)` each group owns one head and eight adjacent query rows, one SIMD group per query; cooperatively stage 16-key K/V blocks, share across queries, use M3 online recurrence, mask `t>pb+s` before exponentiation. All rows participate in barriers, including inactive tail rows. Threadgroup K/V storage 16 KiB, no `S×S` score buffer. Compare last row and interior rows against independent CPU attention with poisoned future keys at base 0 and nonzero. Verify chunk sizes 1151,1152,1153 and 4096, forced alternative split at 512 and `1024+3`; exact coverage, zero future leakage, same M3 tolerances. Use shape-checked dispatch products; the grid-corruption note in `coli_metal_gemm` [G] rules out blindly flattening huge grids.

```bash
kernels
"$MK" -C c METAL=1 tests/bench_olmoe_metal tests/olmoe_metal_driver olmoe
cp c/olmoe "$R/metal"
c/tests/bench_olmoe_metal prefill --out "$R/prefill.json"
check chunks
check logits --workloads "$OLD" --tokens 128
check ppl
ab prefill "$R/metal" 1 3 --oracle-model "$BF"
```

Both measured prompts now fit in **one** CB each, including head. Larger inputs use consecutive capacity-bounded chunks through all layers, same device KV, one wait/chunk and head only at the end. At 1,027 rows there are 8,216 routes/layer, not 1,027 decode submissions. Estimate useful FLOPs `2*S*L*(4*D²+D*E+K*3*D*I)+2*L*D*S*(S+1)+2*D*V` ≈0.093/2.279 TFLOP [E]. At 4 effective TFLOP/s long compute alone takes ~570 ms; no parity at that rate. Target short/long budgets [E] in ms: dense **14/90**, experts including grouping **52/265**, attention and norms **10/60**, head, host and delivery **7/17** = **83/432**. `prefill` bench uses real route histograms from correctness runs and reports useful versus padded work; test smaller M tiles for short prompts if padding dominates. No precision reduction beyond the float16 KV accepted in M0 without separate quality evidence and approval.

**Pass to final measurement:** clean medians ≥105/98 tok/s, ≤0.12/0.60 s TTFT, decode ≥97% of M4 and all quality gates below. Stop if a second clean run still misses after tuning the single largest excess phase. Report the bottleneck and best demonstrated result, not parity. For a failed FP32 tile throughput gate, estimate the gap from measured effective TFLOP/s before requesting any precision change.

### Numerical gate used by M4–M6

`olmoe_metal_driver.c` accepts `--forced FILE`, `--greedy FILE`, `--logits FILE`, `--ids FILE`, `--nll FILE`; input JSON `prompt_ids`, `full_ids` as in `c/ref_olmoe_real.json`. In forced mode prefill once, write every last-row `V`-float vector in native little-endian F32 before freeing it, take argmax for reporting, then feed **the reference ID**, not the argmax, exactly like `tf_nll`. In greedy mode feed its own pick; store raw IDs before decoding. The checker creates fixtures in `$R` from [A] `workloads` via the HF tokenizer without additional specials and from a fresh BF16 `MLXArm.run` returning actual IDs. Record IDs before `ab_bench.py` strips them. Never use decode→re-encode of DATA bytes as the numerical oracle. Run in separate processes because CPU IDOT is cached. No dump I/O in timed runs.
For each workload, verify C `tok_encode` IDs against HF, not just the count. Use fresh processes at `PILOT=0 HOT=0`, cap 64: `COLI_METAL=0 IDOT=1 KV16=0` (default CPU), `COLI_METAL=0 IDOT=0 KV16=0` (FP32 KV), `COLI_METAL=0 IDOT=0 KV16=1` (**matching control**) and `COLI_METAL=1`. Verify effective settings. Extend M0's `--nll` with per-token float64 loss, argmax and top-two margin without dumping logits. Cache CPU evidence only by binary, checkpoint, tokenizer, fixture, output schema, effective `IDOT`, `KV16`, cap and thread settings together. Reuse on exact match only. Test that toggling either precision flag invalidates the cache.

```python
# ctl, gpu: forced logits on the identical prefix; ctl is CPU IDOT=0 KV16=1
n = len(full_ids) - len(prompt_ids)
assert n == (12 if small_fixture else 128)
assert ctl.shape == gpu.shape == (n, 50304)
assert np.isfinite(ctl).all() and np.isfinite(gpu).all()
eps = np.abs(ctl - gpu).max(axis=1)
assert eps.max() <= 0.05
top = np.sort(ctl, axis=1)[:, -2:]; margin = top[:, 1] - top[:, 0]
flip = ctl.argmax(1) != gpu.argmax(1)
assert (margin[flip] <= 2 * eps[flip]).all()
if trajectory == "control-greedy":
    assert len(ctl_ids) == len(gpu_ids) == n
    p = common_prefix(ctl_ids, gpu_ids)
    assert p == n or (flip[p] and margin[p] <= 2 * eps[p])
# perplexity, per ppl-*.json file: mean nats/token over identical token IDs
assert abs(nll_gpu - nll_ctl) <= 0.005
assert nll_gpu <= nll_cpu_default + 0.005
```

- Matching arithmetic control: integrated CPU `IDOT=0 KV16=1`, **not** ARM’s default block-16 activation quantization [C,F]. For both prompts compare every logit on CPU-greedy forced continuations and again on BF16-forced continuations. Require the snippet per prompt and on the small fixture. The margin rule follows from the error bound, so a violation means the dump or the comparison is wrong, not that a gate should move. Prefix lengths are reported and never gated: one near-tie decides them, so a more accurate engine can fork earlier and look worse. On any flip record top two, margin, first differing layer/route and worst logit coordinate. Repeat GPU greedy three times: exact 128/128 self-agreement. Free-running logits after a fork are not comparable.
- Quality is judged by perplexity, not by where two greedy runs fork. Metal must be within 0.005 nats/token of the matching control on every file, and no worse than the **default CPU** by more than 0.005 [E]. Report the BF16 reference NLL from an untimed in-process MLX pass over the same IDs on `$BF`, and each engine's gap to it; the comment on `c/olmoe.c:tf_nll` records 12.11 ppl for this engine against 12.25 for HF BF16 on its own fixture [C]. Report as context, ungated: forced max error against the default CPU, and every greedy prefix, including against BF16 beside the historical 19/32 and MLX-q8's 72/13 [A]. If the current CPU or oracle no longer reproduces the recorded inputs/IDs, reconcile provenance before claiming an improvement. If the control `IDOT=0 KV16=1` is itself worse than the default CPU by more than 0.005, isolate that before tuning: decide whether to emulate block-16 `pack_row` and integer dots in **both** GPU paths or revisit the quality contract; never quietly lower it.

## M6 — Decide parity, not just improvement

**Files:** `reports/mlx-olmoe-ab/metal_gate.py`, `ab_bench.py`, `c/tests/check_olmoe_metal.py`, `docs/metal.md`. Output all raw evidence in fresh `$R` subdirectories. No changes to the recorded experiment.

- [ ] **Regression proof.** `kernels; check modes; check state; check fault; check chunks; check logits --workloads "$OLD" --tokens 128; check ppl`. Repeat the M1 no-clean toggle and CPU checks with the final code. Require every prior correctness gate, no hidden CPU work, no extra wait, ≥100 successive short requests with stable output and ≤32 MiB post-warmup allocation growth. Run the latter with `check repeat --requests 100`. If any fail stop before timed comparison.
- [ ] **Offline first.** Run only `offline` under the current execution brief [F]. Reject any endpoint flags or implicit service fallback before `OMLXArm.__init__` (it sends a health GET [A]). Do not infer oMLX TTFT from MLX: their clocks and serving paths differ. Stop after the offline verdict unless the owner separately authorizes `final`.

```bash
# Offline proof (in-process MLX comparator, no HTTP):
ab offline "$R/metal" 1 10 --oracle-model "$BF"
```

- [ ] **Optional live comparison.** Require a private owner-approved, single-run worker manifest binding the exact origin, PID, start time, executable, model/tokenizer hashes, version, no-cache configuration and authorization expiry to the run. Verify its digest against the owner's out-of-band approval. An environment variable or successful `/health` alone is not approval. Accept only canonical `http://127.0.0.1:<approved-port>` with an unprivileged port other than 8080 or 8191 and a loopback-only listener owned by the verified, isolated GPU worker. No hostname resolution, alternate IP spellings, userinfo, query, fragment, extra path, proxies, redirects or retries. Reject other origins **before any network I/O**. Recheck listener/process identity before each connection and worker evidence after each request. Use fixed `/health` and `/v1/completions` paths with a direct, proxy-free opener, bounded response sizes and a total deadline inside the lease. Abort on any redirect, identity change, unexpected version/model or other client. Do not modify a running service to satisfy these requirements.

```bash
# Separate operation, never the next automatic step after offline:
: "${BENCH_MANIFEST:?approved isolated worker manifest required}"
ab final "$R/metal" 1 10 --worker-manifest "$BENCH_MANIFEST"
```

**Fixed comparison design [E].** Predeclare 10 complete pairs per prompt, two warmups per arm per prompt, 128 greedy tokens, identical prompt bytes and token IDs. Alternate AB/BA (five each); interleave prompt order across rounds so neither workload is always last. Keep the two arms adjacent. No performance-based exclusions or optional extra rounds. Record load, clock, pressure, order and elapsed sequence; report the two order strata, first/second-half medians, range and IQR. Flag a reversal of the paired median verdict by order or half as unstable, not a reason to drop a stratum.

**Bound the cost of a dirty window.** Forty measured arm windows per comparison means that even an illustrative independent 98% clean rate gives only `0.98^40 ≈ 45%` uninterrupted runs [E]. For M6 only, preauthorize at most two spare pairs **total** in the manifest, within the same session, deadline and worker approval. If a release reports transient external contention or load >6, mark both arms diagnostic before inspecting performance. Re-admit cleanly and repeat the entire pair in its original order with a fresh attempt ID. Keep every attempt; score the first valid attempt at each scheduled position. No spares for a runtime retry, crash, missing telemetry, cache hit, RAM pressure, worker change or invalid output. If no spares were authorized, contamination persists, or a new warmup is needed, stop the run. Never splice different sessions. Report exclusions by arm and order; if contamination is systematic, return `INCONCLUSIVE`. This is a proposed scheduling change, not permission to override a stricter execution brief.

**Measure what arrived.** Use a monotonic caller clock from immediately before SUBMIT/HTTP send to first nonempty DATA/SSE and last nonempty delivery. Decode = `(128−first_chunk_tokens)/(last_stamp−first_stamp)`. Require finite positive TTFT and span, ordered timestamps, complete terminal frame, exact emitted count and a verified first-chunk count in `[1,127]` on measured requests. Require raw `usage.prompt_tokens_details.cached_tokens` to be integer zero on **every** completion request, including warmups; missing is not zero. Require the worker's emitted-ID counts aligned to SSE chunks (sum 128 on measured requests) and prompt-ID digest; do not use `tok.encode(last_pieces[0])` or the summary's `or 0` [A]. Record server timing separately. MLX's timer begins after tokenization [A], so its TTFT is diagnostic. Also record cold load-to-READY, prefill-only wall and `S/prefill_s`, RSS, device allocation and hit rate. `S/TTFT` is not pure prefill.

**Why this distinction matters:** all 20 recorded measured HTTP responses in [A] have 11 text chunks for 128 tokens; the harness inferred one token in the first. Short TTFT ranged from 77.0 to 98.1 ms [A], wider than a 5% margin (~4.2 ms [E]). Preserve [A] as a historical target; neither the coalesced stream nor its contended load can certify a new implementation.

- [ ] **Score once on the frozen run.** Both prompts must independently reach absolute Metal medians **≥120.8/112.0 tok/s and ≤0.0833/0.4323 s TTFT** [E, based on A]. `offline` scores these only. `final` must also pass the following for each workload, using unrounded within-pair **C/oMLX** ratios, not a ratio of medians or the harness's inverse summary:

| Caller metric | Paired median | Required endpoint of central 95% bootstrap interval |
|---|---:|---:|
| Decode rate | ≥1.00 | lower ≥0.95 |
| TTFT | ≤1.00 | upper ≤1.05 |

Use `bootstrap_median_ci` on the ten paired ratios per metric (10,000 resamples, seed 20261210 [A]); resample whole rounds, never tokens or independent arms. Report all four intervals as **per-metric**, not joint 95% certainty. A valid missed point target is `MISS`; passing points with a wide interval or unstable order/time strata is `INCONCLUSIVE`. No best-of-two retry or pooling. A larger independent confirmation needs a newly fixed sample size and schedule approved before collection. A pass means observed median parity within these uncertainty limits on these two prompts, not proof of equality, tail latency, multi-user scalability or general model quality. Keep default CPU; only publish measured opt-in instructions in `docs/metal.md` after a passing or explicitly accepted sub-parity release.

## M7 — Conditional: submit the next greedy token before reading the current one

Run only if M6's decode gate misses **and** the measured host serial time per token (completion to next commit, from M4's counters) is at least the deficit, or if the owner asks. Otherwise skip it: it adds a second decode path.

**Files:** `c/olmoe_metal_kernels.inc`, `c/backend_metal.{h,mm}`, `c/olmoe_metal_chain.h`, `c/olmoe.c` (greedy decode loops only), the driver and checker.

- [ ] **Device argmax.** New `om_argmax(logits,pick,fault)` writes a frame-local token, not `out_ids[pb+1]` past a full context. Lowest ID wins ties as in `argmax_v` [C]. Nonfinite logits set fault and a bounded sentinel. `run_om_argmax`: ties, IDs 0/V−1, NaN, infinities and last context position.
- [ ] **Depth-one submit-ahead.** New `coli_metal_olmoe_greedy_step` for greedy `serve_one` and `generate` only when `OLM_METAL_AHEAD=1`, no logit dump/gap, no teacher forcing or chat. Check actual mode, not CHAT's temperature default. Ping-pong two tracked frames for fault, raw scores, routes and host-visible results. Give the GPU handoff a separate tracked pick/validity ring of three entries so the predecessor's pick is not reused while the successor reads it. Do not reuse until GPU consumers finish and CPU publication completes. Use one ordered queue with tracked producer→consumer dependencies for KV, scratch and pick. Initialize validity before reuse; `om_embed` must guard generation, fault and ID bounds even if the producer failed to write. Never depend on a host signal from a failed CB to unblock the next. Keep the M4 path if ordering cannot be proven.
- [ ] **Publish in order only.** Submit one successor only if another step is legal (`pb+1<ctx` and remaining budget requires it); never step SERVE's known final token. Wait for the predecessor, verify status, then publish it once. On unexpected EOS/STOP/CANCEL drain and discard any successor without logical KV advance or books/history updates. On failure drain both, discard unaccepted work, invalidate stale frames and use M4's retry policy from accepted history for required work only. No replay that emits a token after cancellation. Record useful commits and discarded commits separately.

```bash
kernels
"$MK" -C c METAL=1 tests/olmoe_metal_driver olmoe
cp c/olmoe "$R/metal"
check ahead
ab ahead "$R/metal" 1 6 --compare-ahead
```

`ahead`: on both prompts require exact 128-ID agreement with synchronous execution. Inject failed predecessor, failed successor, stale pick, delayed completion, STOP/CANCEL at first and middle tokens, EOS, exact limit and full context. Require matching accepted KV length, counters, history and next-request output. `--compare-ahead` alternates off/on order for six clean pairs per prompt, same binary and inputs. For 128-token SERVE require 127 useful decode commits and zero speculative overruns at the known limit. Replace only the M4 pre-encoding counters for the ahead arm with depth ≤1, committed = useful + discarded, every CB drained, zero retries and no discarded publication. Require paired median savings `1000/rate_off − 1000/rate_on` in ms/token ≥ half the measured off-arm serial gap on both prompts and no TTFT gate regression. Otherwise remove the path. An unexpected stop can still waste one token (~8 ms [E]); report cancel-to-idle p95 and peak memory. Repeat M6 with `OLM_METAL_AHEAD=1` explicitly recorded, including offline before any newly authorized final comparison.

## Decision points and rejected alternatives

**In increasing experiment cost:** handoff/hash and tokenizer mismatch → M0 control; KV loss → M0 CPU control; queue and bandwidth risk → M0 probes; skipped compiler errors or stale binaries → M1; duplicate residency → M2; real projection cost, tile throughput and arithmetic → M3; state leakage or extra waits → M4; ragged expert efficiency and TTFT → M5; paired caller latency → M6; recoverable host gap → M7. Do not extrapolate to arbitrary context lengths: at 4,096 positions KV alone reads ~537 MB/token, giving ~93 tok/s at the illustrative 195 GB/s all-in rate [E]. Report a separate context sweep at 128/1,024/2,048/4,096 positions via M3 `attention`, never average it into the prompt gates. Additional slots cost 512 MiB each before scratch; this is a single-stream design.

**Owner decisions:** approve the revised execution scope and hash, approved local tooling and a quiet window. Keep `final` disabled unless a separate worker meeting M6 is authorized. A blocked measurement is not permission to loosen a threshold, change precision or contact a service.

- **Rebase onto `upstream/dev` `48d196c3` or v2.4.0:** gains chain entrypoints, recovery and chunking; costs a release migration across roughly 3,800 commits [B], revalidating tokenizer, KV defaults, loader, protocol and both CPU fixes. Neither supplies an OLMoE Metal encoder. Borrow [U]’s control flow, avoid changing the control engine.
- **Vulkan via MoltenVK:** [U] `c/olmoe_chain.h:olc_forward_seg` can keep resident layers on device through `olc_dmoe`—not invariably a host trip. But `c/vk_dmoe.h:vkc_dmoe_prepare` gates large rows by format via `vkc_moe_rows_ready`; its documented grouped path is for block formats, not proof for merged row-I8. Ineligible layers submit, finish and route on host. Requires verifying translated shader/address features, full tier residency and grouped prefill plus a Vulkan deployment. No measured win on this Mac.
- **Whole lazy MLX C graph:** serious fallback if native kernels miss. A graph with device KV, RMS/RoPE/SDPA, gathered QMM and one evaluation could avoid [X]’s 65 fences; [X] measured **27.1 vs 38.5 tok/s**, max error **1.10e-5**, not a graph test. `reports/Colibri MLX C integration.md` documents stacked-array ownership, signed-to-affine repack (`q+128`, repeated scales, bias `−128*scale`), allocator and runtime costs. One graph is not a guarantee of one Metal CB. No parity evidence for these exact merged weights; using the other checkpoint would change the question.
- **Inkling-style experts only:** `c/inkling.c:46–54,782–788` demonstrates the easy opt-in and aligned slabs. But `backend_metal.mm:moe_submit/moe_finish` packs on host, waits and **scatter-adds on CPU**, notwithstanding the high-level block description. Leaves dense, attention, routing and head on CPU with at least one boundary per layer. Useful kernel precedent, not the target architecture.
