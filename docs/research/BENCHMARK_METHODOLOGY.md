# Benchmark contract and next authorized session

## What the result means

The default score is the inverse of warm, single-request end-to-end seconds on a reproducible chat workload. It includes queuing, prompt handling, generation and stream completion. Model load is a separate observation. A user who commonly starts a model for one request should add load time to response time. Short generated answers can otherwise appear faster than full responses.

Placement search holds KV precision fixed. Quantized KV and mixed-weight variants require separate quality evaluation. Production Auto Optimize screens a bounded set with a warm-up and one measured sample per candidate. It remeasures the reference and eligible challengers that beat it in matched screening, normally with three repeats each. Higher-score metrics use throughput directly for decode or uncached prefill and inverse latency for TTFT. The challenger must pass every numerical and transport check, match per-salt prompt/output digests, counts and reported cache state, exceed the reference score by 10%, and have its worst verification score exceed the reference's best. This is a conservative screening rule. Three trials cannot establish a population confidence interval. The longest-fill mode tries increasing capacities up to the caller's requested limit and reports observed prompt fills. The separate server objective times synchronized bursts (two concurrent requests by default), scores total emitted tokens divided by burst wall time, retains each response and verifies identical per-client work. It measures burst service only. Steady arrival-rate and tail-SLO tests remain separate.

The timed chat workload asks for a shift handoff from seeded shipment notes. It embeds a per-prompt verification code at a seeded position and checks that the code appears in the visible answer. This checks retrieval at the actual fill. The arithmetic fixture requires the visible greedy answer 43 to “What is 17 + 26?” after trimming whitespace. A valid model that formats the answer differently or exhausts its reasoning budget fails conservatively. The timed output hash adds a deterministic, model-specific comparison with the reference for each prompt. Identical text alone cannot establish logit equivalence. For backend development collect token IDs, reference logits at fixed positions, log probabilities, top-k overlap and divergence at near ties on replayed input IDs. For quantization or draft variants add blinded evaluation with held-out language perplexity, reproducible coding pass@1, exact-match reasoning and tool schema/argument correctness. Record dataset version, item IDs, scoring implementation and confidence intervals. A regression or an unresolved tokenizer mismatch disqualifies a cross-backend quality claim.

## Measurement fields

| Field | Definition and checks |
|---|---|
| Model load | Process start through a positive HTTP ready response, including backend startup. First load after an independently documented cold OS cache, warm process restart and warm in-process request are three distinct states. Restarting a process alone does not clear the OS cache. |
| Prompt and fill | Keep requested word-generator target, salt, prompt SHA, chat template, tokenizer identity, actual usage.prompt_tokens and generated count. The template and BOS can add tokens. Start-of-decode fill equals full prompt usage only under a verified backend usage contract with no truncation or shifting. |
| Prefill | Engine processed tokens / engine prompt seconds. Preserve prompt_n=0. Missing counters yield unavailable. A positive prompt time and zero processed tokens do not count as uncached throughput. Report cache_n separately. A salted body can still share BOS or chat-template prefixes. |
| Cached prefix | Replay an identical prompt immediately, same session/slot when supported. Record processed and reused counts and wall time. If cache state is unobservable, label it unknown. Avoid combining warm-template and zero-reuse rows. |
| TTFT and decode | TTFT is submit to first nonempty content or reasoning fragment. Record first visible content separately when reasoning is hidden by the backend. Client decode estimate is (completion_tokens − 1) / (last text fragment − first text fragment). One chunk cannot give an inter-token rate. SSE coalescing, invisible EOS, buffered reasoning and draft counters require explicit qualification. Preserve backend predicted_n/predicted_ms alongside client results. |
| End to end | Submit through completed stream. Record actual output length and finish reason. Compare same sampled outputs and token counts, or reject the comparison. The current greedy workload uses an output cap and can reject a reasoning model that spends the budget before emitting the code. An early EOS is an actual shorter response. |
| Telemetry | Sample NVML device usage, CPU and backend RSS, clocks, power, PCIe counters if supported, commit and disk I/O over trial timestamps. Peak means highest sampled value. Current polling interval is 500 ms. GPU memory-utilization % is activity, not transferred GB/s. Treat unavailable signals as missing. Record externally collected fault, allocation, expert hit/miss, route bytes and Nsight/ETW traces by run ID. |
| Identity | Save build, executable digest, exact argv, model digest for each shard, enabled features, host/driver, firmware RAM arrangement and concurrent loads. Match prompt template, endpoint, model revision, KV dtype, output cap, sampling settings, context and slot count. Report model variant changes separately. |

Automatic profile reuse checks the model and runtime file stamps, optional content hashes, backend ID, driver and visible hardware, OS and protocol revision. A repeat optimization also requires similar free-memory buckets and evidence less than an hour old. A prior compatible profile seeds the next search. Legacy rows remain available for inspection and manual restoration. New recommendations require current evidence. File stamps can miss replacements that preserve size and mtime. Re-hash all artifacts, tokenizer resources and runtime libraries for publication. A power-plan, thermal or load change can justify an explicit API refresh despite a matching key.

## Experiment matrix

| Dimension | Required levels | Compare within |
|---|---|---|
| Model | Small dense GGUF for harness validation, Inkling IQ4_NL GGUF for MoE, published .ninfer as separate variant | Same bytes and tokenizer for direct claims |
| Execution | Explicit CPU layers=0 with backend device-offload counters checked, dense model fully GPU-resident, hybrid layer/host expert placements | Same KV dtype, batch, slots and prompt fill |
| Prompt | Short ~256, medium ~1024, long progressively filled 4K, 8K, 16K, 32K, 64K, 128K, 256K where feasible | Actual token IDs and actual fill, including template |
| Request state | Cold load, warm restart, uncached prompt, repeated prefix, steady decode | Identical cache protocol |
| Repetition | At least one recorded warm-up excluded from comparisons, then ≥5 matched prompt salts per block and ≥3 independently ordered load blocks for research | Compare paired effects per prompt and per load block |
| Service | Concurrency 1 interactive. Future server runs sweep arrival rate, concurrency and memory admission | Equal arrival trace and p95/p99 latency SLO |

For research, alternate or randomize AB/BA order across load blocks with a recorded seed. Report all raw rows, medians, spread, failures and actual number of independent blocks. Increase blocks until a paired interval for latency reduction resolves a predeclared meaningful effect (initial target 10%). Resample whole load blocks before prompts, or report an inconclusive comparison when there are too few independent blocks. Measure clock, temperature, GPU budget and competing processes at start/end. Retain OOM, timeout, malformed response, quality mismatch and context-shift outcomes. Do not pool medians across prompt lengths or label one unreplicated observation significant.

## Manual commands after GPU authorization

The standalone collector owns a separate backend child and does not open the product database. It writes to a new UUID directory under the chosen output root and flushes one JSONL event per observation. Existing historical reports use fixed names in the old forensic tool. Use this new collector for new evidence. Commands below are **future workload launches**. In this review only metadata inspection, CLI parsing and mocked tests ran.

From the repository root, smoke-test the small dense model first. The following PowerShell creates a uniquely named input specification. Each requested configuration starts a model.

```powershell
$runSpec = Join-Path $env:TEMP ("nis-dense-" + [guid]::NewGuid() + ".json")
@{
  backend = "llama.cpp"
  executable = "backend_store/llama.cpp/b12631/bin/llama-server.exe"
  model = "models/Qwen3-0.6B-Q8_0.gguf"
  repeats = 5
  repeat_prefix = $true
  workloads = @(@{prompt_tokens=256; output_tokens=64}, @{prompt_tokens=1024; output_tokens=128})
  configs = @(@{context_tokens=4096; gpu_layers=0; parallel_slots=1},
              @{context_tokens=4096; gpu_layers=999; parallel_slots=1})
} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $runSpec -Encoding utf8
.\.venv\Scripts\python -m tools.research.benchmark --spec $runSpec --output reports/research
```

1. Verify executable and artifact SHA, response fixture, token counts, cache accounting, one effective slot and correct CPU/GPU residency. For strict CPU-only mode use a CPU backend or verified device-none controls. Layer count alone does not rule out GPU scratch or KV operations.
2. Collect a fresh MoE reference with the same executable, Inkling IQ4_NL, context 4096, one slot, 8 threads, FA on, Q8_0 K/V, CPU experts, 512 MiB cache, CPU share 0.5. Repeat the exact flags with layers 14 vs omitted (JSON null), then repeat with cache sizes and shares one at a time. Record actual layer assignments, including messages that the loader bypassed fitting. Start with short prompts. Record the old raw-completion protocol separately if reproducing the historical 3.36 claim.
3. Collect CPU/DMA service curves with measured bytes, route IDs, multiplicity, hit/miss, per-layer phase duration and sync/idle time. Correlate CUDA events with host timers and WDDM residency over the same requests. If deployed builds do not expose counters, an instrumented upstream build is a distinct backend build. Compare instrumented and stock overhead first.
4. Advance to larger filled contexts only after successful load, generation, retrieval correctness and stable memory at the prior fill. Use tokenizer-calibrated prompts, disable context shift or detect it, inspect loader capacity, reserve output room, and run a final actual-fill boundary test. Stop the experiment on paging instability or mismatch. This is a test protocol under user control.
5. Run the NInfer .ninfer artifact against its own reference with the same prompt/cap. Report missing counters, target-only vs assisted mode and max memory. Cross-quant numbers are descriptive. For exact speculation record proposals, accepts, rejects, draft time, target verify time, emitted tokens, draft KV/device displacement, per-token likelihood checks and distributional comparisons over seeds.
6. Only after those baselines try the isolated placement prediction on held-out traces. Save predicted split before looking at measured winner. Publish no speedup unless correctness passes, the paired interval clears the declared margin and memory budgets hold. Retain negative and inconclusive results.

Missing today are backend-specific logit fixtures, an automated tokenizer-exact fill builder, per-token expert residency traces, cold OS-cache control and an arrival-rate-controlled server driver. Their results must remain explicitly unverified.
