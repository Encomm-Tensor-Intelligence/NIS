# Low-VRAM research hypotheses

These are predictions to test. Ranks express engineering judgment on this machine. Probability is qualitative because no candidate has an independently replicated GPU result.

| Rank | Candidate | Expected benefit | Evidence for mechanism | Effort | Compatibility | Novelty assessment | Chance of meaningful gain |
|---|---|---|---|---|---|---|---|
| 1 | Visit- and byte-aware budget between shared weights, hot experts and KV | High if placement changes near the memory boundary | Strong for unequal sizes and loop visits, weak for their latency effect | Low for planning, medium for native placement | Any backend exposing placement and sizes | New combination | Medium |
| 2 | Phase-specific CPU/DMA crossover with measured contention | High if simultaneous CPU and DMA compete | Prior work and fixed-share implementation, no local service curves | Medium to high | Discrete accelerators with CPU fallback | Potentially novel interaction model | Medium |
| 3 | Request-class expert warming under a hard byte budget | Medium if route locality survives prompt shifts | Prior sequence-trace evidence | Medium | MoE with route counters | Established technique with a variant | Low to medium |
| 4 | Allocate KV by actual layer window and loop state | High at long fills, small at short fills | Header pattern known, runtime allocation unresolved | Medium | Models with mixed local/global attention | Existing technique with an integration opportunity | Medium for capacity, unknown for latency |
| 5 | Bounded disk staging for cold experts outside RAM | Potentially high for model capacity | Working upstream disk path, no local p95 | High | Models and backends with explicit disk residency | New combination | Low for interactive latency |
| 6 | Memory-aware exact speculation | Medium for high-acceptance tasks | Exact algorithm established, local accept/overhead unknown | Medium | Compatible tokenizer and draft mechanism | Existing technique with an implementation opportunity | Low to medium |
| 7 | Stable-shape graph reuse around MoE dispatch | Bounded by measured launch gap | Existing CUDA graphs and prefetch in ggml | High | Backend-specific | Existing technique with an implementation opportunity | Low until traced |

## 1. Visit- and byte-aware placement

**Mechanism and possible contribution.** Rank placements by saved critical-path service per additional device byte. Charge repeated physical layers once for storage and once per visit for service. Charge context-dependent KV before allocating expert slots. Existing llama.cpp cache/tuner and Maya profiles already exploit hotness. The incremental test is whether unequal expert sizes and effective WDDM budgets explain placement reversals beyond the installed tuner's predictions.

**Model and resources.** Maximize the sum of expected avoided host or transfer time subject to shared tensors + selected experts + actual KV + graph scratch ≤ measured device budget. Fit avoided time from layer-level observations. Run on a single CPU/discrete GPU with model headers, loader placements, routing counters and a DXGI budget trace. The calibrator needs O(layers + observed experts) metadata. Model tensors remain unchanged. Mistaking an alias, a shared expert or a repeated logical layer for extra storage corrupts the plan.

**Prototype and falsification.** The isolated `tools/research/placement.py:footprint` reads stored spans and emits per-layer groups and logical selected bytes. It is the first, CPU-verifiable stage. Next join spans to loader tensors and route counts, fit service savings on one prompt set and freeze budget choices. Compare to the official tuner and fixed splits at two contexts on held-out prompts. Advance only with ≥10% lower interactive median, a paired interval excluding zero and no p95/memory regression. Abandon placement changes if observed residency never changes or remaining critical-path time is below the threshold.

## 2. CPU/DMA crossover under contention

**Mechanism and possible contribution.** Choose how many misses per group to execute on CPU, how many to upload and how many hits to serve on GPU. Fiddler chooses placement from expert workload, and llama.cpp already overlaps a fixed share of CPU misses. The question is whether measured DRAM interference and synchronization change the crossover between decode, sparse prefill and larger tiles on a desktop.

**Model and resources.** For m misses and x host executions, minimize max(x·t_cpu·a, t_hits + (m−x)·(t_upload·b + t_gpu)) + t_join. Fit a and b under simultaneous CPU and DMA, at each expert size and token multiplicity. Requires calibrated group timings and a bound on pinned staging. Resident bytes are unchanged under a fixed hit trace. Native implementation would need event-safe buffer ownership, identical routed experts, ordered reduction and protection against eviction before a copy or kernel completes. Offline complexity is O(m) per group.

**Prototype and falsification.** `tools/research/placement.py:schedule` enumerates the splits. Input is a JSON array with the following fields. The row below is a unit fixture in microseconds. Its output is an arithmetic check only.

```json
[{"misses":4,"cpu_us":12,"upload_us":8,"gpu_us":2,"hit_gpu_us":0,"sync_us":2,"cpu_slowdown":1,"copy_slowdown":1}]
```

Run `python -m tools.research.placement --groups <measured-groups.json>`. For the fixture it selects two CPU misses. Increasing the CPU slowdown factor to ten changes the optimum to zero. Collect CPU-only, DMA-only, hit-only and mixed timings on training prompts, freeze coefficients, then compare dispatch regret and end-to-end latency against the official fitted CPU-share policy on held-out prompts. Stop if mixed-service calibration fails to predict the direction of most split changes, or if the best achievable gain is below the paired noise margin. The prototype excludes inter-group overlap, eviction evolution and multi-stream GPU concurrency. Include those effects before a native implementation.

## 3. Request-class warming

**Mechanism and possible contribution.** Reuse per-sequence expert histories for a short prefix to choose a bounded warm set for later layers. MoE-Infinity and Maya already provide activation tracing and profile warming. The narrower question is whether paying a byte-priced warm-up only after a stable prefix signature helps on mixed desktop prompts.

**Model and resources.** Warm expert e when expected_future_hits × saved_service exceeds upload cost + opportunity cost of the evicted bytes. Use an O(layers × experts) frequency sketch, bounded device slots and a cancelable transfer stream. Predict only residency. Always execute the actual router output. Incorrect prediction can waste bandwidth or evict hot experts. A race over a slot can corrupt outputs.

**PoC and decision.** Chronologically split route traces by request, replay empty-cache ClassLRU, persistent static profile and adaptive warming, including cold-start cost for each. Measure wasted bytes, hit-weighted service, TTFT and decode at equal budgets. Proceed only with repeatable end-to-end gains across at least two prompt classes. Abandon if prefix-based hit prediction fails to beat a global prior or startup cost consumes the saved decode time.

## 4. Window- and loop-aware KV budgets

**Mechanism and possible contribution.** Match each backend's actual allocation and attention semantics, then choose KV precision and context-specific placement. Sliding windows, chunked prefill, quantized KV and prefix reuse already exist. The integration opportunity is selecting among supported combinations using measured fill and quality.

**Model and resources.** Sum per-layer KV bytes × effective allocated positions, using full length for global layers and a bounded window only where the loader supports it. In decode measure attention reads at actual fill. Separate physical blocks from logical recurrent states. Needs model metadata, loader buffers and retrieval tests at true long fill. Host KV consumes RAM and link traffic. A wrong window or a dropped global layer breaks retrieval.

**PoC and decision.** Capture predicted versus allocated bytes over window crossings and multiple contexts. Check deterministic reference output plus position-sensitive retrieval beyond the window, including early and late evidence. Compare quality for each KV dtype and TTFT/decode after filling the cache. Require ≤10% allocation prediction error on held-out fills and a new verified capacity or latency win. Abandon the optimization if the backend already gives the same layout or gains come from silent truncation.

## 5. Bounded NVMe staging

**Mechanism and possible contribution.** Stage only the exact expert blocks needed by the active sequence, use bounded lookahead and avoid displacing the hot host working set. FlexGen, PowerInfer-2 and NInfer disk experts cover offload and I/O pipelining. Test if queue-depth control and measured Windows memory pressure preserve interactive tails.

**Model and resources.** Miss latency ≥ random read latency + bytes/effective SSD bandwidth + H2D time along serial dependencies. Hide only the overlap visible in traces. Storage must exceed available RAM for a capacity experiment. Bound two host staging buffers plus GPU slots and measure actual OS file cache. File identity, offsets, slot reuse and cancellation are correctness risks.

**PoC and decision.** First replay recorded reads into disposable staging buffers using a read-only artifact. Then compare explicit disk mode with host/mmap under matched memory pressure, short and long requests, cold and warm cache. Publish load time, p50/p95 token gap and sustained throughput. Abandon interactive work if p95 gaps exceed the agreed latency budget, or measured miss service alone already exhausts it. Retain a separately labeled batch/capacity result.

## 6. Memory-aware speculation

**Mechanism and possible contribution.** Pick draft length using observed acceptance and the device memory displaced by the draft model or head. Exact speculative decoding already exists. Test whether a short context-dependent policy beats the installed default on an 8 GiB envelope.

**Model and resources.** Net seconds per emitted token = (draft + target verify + sampling/sync time) / emitted target-distribution tokens. Charge draft weights, both KV caches, target scratch and any host/device spill. Requires compatible vocabulary, sampler and a target-only reference. Rejecting proposals incorrectly changes the distribution.

**PoC and decision.** Sweep target-only and short proposal lengths on fixed prompts with identical target sampling. Record all proposed, accepted, rejected and emitted counts. Test greedy outputs, reference probabilities and a prespecified distributional test with adequate sample size. Adopt only when the latency interval clears the threshold and independent quality tests pass. Abandon if draft overhead plus displaced target weights exceeds verified-token savings.

## 7. Graph reuse and dispatch fusion

**Mechanism and possible contribution.** Reuse backend graphs for repeated active-expert shapes and combine small gather/scatter steps only on measured critical paths. ggml already supports CUDA graphs, fusion and split-input prefetch. A second graph layer could add overhead.

**Model and resources.** Maximum recoverable latency ≤ exposed launches × measured per-launch gap plus proven redundant synchronization. Charge shape-bucket workspaces, capture time and persistent allocations. Requires Nsight Systems/kernel traces and a reproducible high-gap shape. Pointer invalidation, mismatched expert order and reduction precision can invalidate results.

**PoC and decision.** Start with timelines and an existing graph on/off comparison if the installed build supports it. Group by shape, compare captures and steady hits, then prototype a single backend patch only if the measured Amdahl ceiling clears the target. Reject if gaps overlap useful work, memory displaces a faster configuration or logit tolerance fails.

The two selected prototypes are offline and independent of the product runtime. Proposed thresholds guide a research decision and do not restrict a user's inference settings.
