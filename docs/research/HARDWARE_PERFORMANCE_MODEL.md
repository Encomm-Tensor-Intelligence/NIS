# Hardware model for interactive inference

## Inventory and limits

All rates below use decimal bytes per second. Reported capacities labeled MiB or GiB use binary units. The reference workload is one active sequence. Batch prefill and decode have different reuse and dependency graphs.

| Resource | Theoretical reference | Observation on this machine |
|---|---|---|
| GPU | Reference GA104 RTX 3070 has 448 GB/s external GDDR6 bandwidth and 20.3 TFLOP/s FP32 peak. Neither number describes a block-quantized matvec kernel. | Read-only nvidia-smi query returned sm_86, 8192 MiB, driver 621.24. Sustained VRAM bandwidth, effective dequant-matvec rate and tensor-core utilization remain unmeasured. [NVIDIA GA10x whitepaper, Table 10](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf) |
| CPU | Ryzen 7 3700X, Zen 2, 8 cores / 16 threads. A clock times an ideal instruction issue rate gives a compute ceiling only for a specified instruction and vector width. | CIM confirmed CPU and core counts. A single-thread .NET Vector<float> accumulator over 32,768 resident floats, 1,024 traversals and a warm-up produced 1.03 GFLOP/s median over five runs (0.99–1.14). Inputs were all ones, checksum 33,554,432. This measures that JIT loop, including its dependent accumulator. The CPU quant kernel requires a separate calibration. [AMD processor specifications](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-3000-series/amd-ryzen-7-3700x.html) |
| Host DRAM | Two 64-bit DDR4-3200 channels give 51.2 GB/s aggregate peak. | SMBIOS reported two 16 GiB DIMMs, P0 CHANNEL A / B, configured at 3200. Firmware labels show population. Interleaving efficiency requires measurement. A bounded one-thread ctypes.memmove between two warmed 64 MiB buffers produced 11.60 GB/s median **payload** rate. Seven times in ms were 7.267, 4.939, 6.960, 5.444, 5.259, 9.290, 5.786. A copy reads and writes memory. This observation does not set the ceiling for multithreaded streaming reads. |
| PCIe | Gen3 ×16 at 8 GT/s with 128/130 encoding gives 15.754 GB/s per direction before transaction overhead. | nvidia-smi reported current **and maximum** Gen3 ×16 on this platform. Actual pinned H2D, D2H, simultaneous transfers and pageable staging require measurement. |
| OS / storage | Capacity depends on local video memory budgets, commit, locked pages and filesystem cache. | Windows 11 build 26300, WDDM confirmed by nvidia-smi. A passive OS snapshot returned 22,114 MiB committed against a 46,968 MiB commit limit. The historical PCIe counter is null. Device occupancy, BAR1 and pagefile use cannot diagnose GPU evictions. Obtain DXGI local/non-local budget and current usage for the backend, ETW residency/fault events, and simultaneously sampled commit. [Microsoft DXGI budgeting](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info) |

Host copy reproduction uses Python ctypes.create_string_buffer for both buffers, ctypes.memmove for one warm-up, then seven copies timed individually with perf_counter. Divide 67,108,864 by the median elapsed seconds. This is a desktop snapshot with ordinary scheduling noise.

## Artifact and working set

Header-only inspection of the local Inkling-2-Mini-IQ4_NL.gguf read 11,977,603 metadata bytes. The whole file is 17,627,940,768 bytes. Sorted tensor offsets account for 15,797,846,016 routed-expert bytes and 1,818,117,120 other bytes, including alignment. The remaining 11,977,632 bytes are header and alignment before the data region. Both separate down and fused gate/up tensors participate. This partition is reproducible without reading any tensor payload.

```powershell
.\.venv\Scripts\python -m tools.research.placement --gguf models/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf
```

The file describes 24 physical layers, 128 experts, top-8 routing, and a three-pass loop over layers [6,18). The prototype charges 48 layer visits per decode. Layers 0–19 contain 573,308,928 expert bytes each. Layers 20–23 contain 1,082,916,864 each. Assuming equal-sized experts within each layer and all three projections read, the sum of selected expert spans over visits is **1,847,328,768 bytes per token**. This is logical weight demand. Cache residency, reuse between visits and dequantization determine physical traffic. A 512 MiB cache cannot cover all experts but its hit rate depends on the route distribution. The 1.82 GB non-expert partition includes embeddings and other tensors with very different access patterns. Charging all bytes to every token would overstate its traffic.

For ordinary grouped-query attention, layer KV storage equals `sequences × allocated positions × Hkv × (Dk × bytes_k + Dv × bytes_v)`. Use stored block sizes, effective KV layers and actual cache policy. With Qwen3-0.6B at F16, 28 × 8 × 128 × 4 = 114,688 B/token, or 448 MiB at 4096. Inkling's metadata marks 20 of 24 physical layers as windowed (1024) and 4 global. Logical attention reads scale with min(filled length, window) on those layers and full filled length on global layers. Verify whether repeated layers share cache storage and whether the runtime allocates full or windowed buffers before applying a multiplier. Account separately for parallel slots, padding, recurrent state, graph workspaces, pinned staging and the draft model.

## Phase-dependent service model

For each dependency stage j, measure compute work Fc/Fg, DRAM bytes R, device bytes V, H2D/D2H bytes U/D and storage miss bytes S. Use sustainable rates Pcpu/Pgpu for the actual quant kernel, Br/Bv for the stream shape, Bu/Bd for transfer directions and Bs for the observed storage access size. A lower bound with ideal concurrency is

```text
t_j >= max(Fc/Pcpu, Fg/Pgpu, R/Br, V/Bv, U/Bu, D/Bd, S/Bs)
T >= longest dependency path through these stages
```

Sum sequential layer stages on that path. Within a stage take the maximum only for operations capable of overlapping. H2D consumes host reads and writes device memory, so include those bytes in R/V as well. A serial upload followed by a GPU kernel has a sum dependency. Copying pageable host buffers may add a staging copy and synchronization. Add measured non-overlapped launch latency, event joins, host scheduling, allocator stalls and page faults. CUDA event durations and client wall time measure different intervals. [NVIDIA CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)

Decode at batch one is often a bandwidth-sensitive matvec. If every selected expert byte crossed PCIe once, its **transfer segment alone** would take at least 117.3 ms/token at the link ceiling. If all selected expert bytes instead came from DRAM exactly once, their ideal DRAM service would take at least 36.1 ms at 51.2 GB/s. Neither assumption is established for this run. These are conditional lower bounds, not throughput predictions. At 25% upload byte share the link term would be 29.3 ms before overhead. This illustrates why a byte-weighted miss counter is more informative than a hit count.

Prefill processes several tokens per tile. For m independently routed tokens with inclusion probability p_e per token, expected distinct experts is sum_e [1 − (1 − p_e)^m]. Real correlations require routing traces. Loaded expert bytes can be amortized over that tile, while projection FLOPs rise with tokens. Dense GEMMs may become compute-bound. Attention cost also scales with actual prompt length, previous cached length and windowing. Split load-to-ready, first request, uncached prefill, first sampled token and steady decode.

| Phase | Current evidence | Discriminating measurement |
|---|---|---|
| Load | Historical logs show long load intervals and override/fit warnings. | Separate file I/O, OS cache, allocation, pinning, H2D and graph initialization. Record cold-after-reboot and warm-restart separately. |
| Short prefill | Historical Qwen rows show cache_n=0 and widely different warm-up and later times. | GPU kernel FLOPs/occupancy and time by expert token multiplicity. Fixed input IDs across tile sizes. |
| Short decode | CPU busy, moderate GPU utilization and four layers excluded from the historical cache. Which resource gates the critical path remains unresolved. | Count CPU expert time, device hits, upload bytes, effective bandwidth, gaps and event joins on the same token timeline. |
| Long prefill/decode | Nominal context is known. A 4K server with a 336-token prompt proves performance at that fill only. | Sustained actual fills, per-layer KV bytes, attention time, cache state, DXGI budget and page-in events. |
| Larger than RAM | No local evidence of interactive NVMe feasibility. | Read-size distribution, random-read p95, hard faults, queue depth and overlap, with a bounded staging pool. |

In the authorized calibration session, measure 1/8/32/128 MiB transfer sweeps both ways with pageable and pinned buffers, warm and first allocations, and one concurrent CPU expert workload. Increase pinned budget only inside the chosen test envelope. Measure event overhead with empty work, local VRAM copy bandwidth and the real quantized matvec separately. A pinning failure gives an environment-specific observation, never a universal pinning limit. Until then the model has unknown coefficients and provides no new end-to-end TPS estimate.
