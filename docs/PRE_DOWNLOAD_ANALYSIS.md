# Pre-download analysis (Stage A — PREDICTED OPTIMIZATION)

NIS answers "will this model run on my computer, which version should I download, and about
how fast is it" **before anything is downloaded**. Nothing here loads a model, starts the
engine or downloads weights. After the download, Auto Optimize (Stage B) measures the real
model and its **BEST VERIFIED** result replaces the **BEST PREDICTED** one; the two never
share a label.

## What is read from a repository

| Source | How | Bound |
|---|---|---|
| Repository manifest (file names, sizes, SHA-256, revision) | Hugging Face Hub API, memoized 5 min | one small JSON call |
| GGUF header (architecture facts, tokenizer, tensor directory) | HTTP range reads of the file's front | 96 MiB per file header; typical 11 MB |
| Safetensors header, `config.json` | range reads | 4 MiB / 2 MiB |

Rules the reader enforces before any body byte is accepted: the answer must be `206`, its
`Content-Range` must start exactly where it was asked, it must not announce more bytes than
requested, and the total may not exceed the budget. A server that answers a range request
with `200` is dropped unread (`tests/unit/test_remote_meta.py`).

A header larger than 8 MiB is fetched by up to 8 parallel range requests; over-read when the
parser stops is bounded (about 8 MiB worst case). What is transferred is what is parsed: an
11 MB header costs about 17–20 MB, a 640 MB file is never touched.

## What the planner does

1. **Facts from the header only** — architecture, dense / MoE / looped, parameters total and
   active, layers, heads, KV geometry, trained context (`services/models/architecture.py`).
   Missing facts stay `None`; nothing is inferred from a repository or file name.
2. **Candidates** — for one file at one context: entire model on GPU, fewer GPU layers,
   experts in system memory, a mix, CPU-only; KV precision and microbatch are only reduced
   when memory demands it (`services/performance/preflight.py:search`).
3. **Pruning** — the same memory planner used after download (`memory_plan.py`) against the
   computer's capacity: VRAM total, installed RAM less 2 GiB, CPU/GPU overlap. A placement
   that only fits by paging more than 10 % over the RAM budget is not "feasible".
4. **Ranking** — by the analytical cost model (`costmodel.py`): GPU memory bandwidth
   (manufacturer's specification for the detected card), RAM bandwidth (SMBIOS modules, or a
   stated assumption), PCIe (NVML link), CPU rates. Speeds the model cannot resolve (0.2 %)
   are ties and go to the placement that keeps more of the model on the GPU.
5. **Verdict** — GOOD FIT / HYBRID / SLOW EXPECTED / NOT SUPPORTED / UNKNOWN, with reasons:
   - NOT SUPPORTED: no placement fits the memory, or the file is not a language model;
   - SLOW EXPECTED: even the optimistic speed is below 5 tokens/s, or the placement only
     fits by paging;
   - UNKNOWN: the engine does not list the architecture, the header could not be read, the
     hardware is not detected, or the repository holds no language-model file.
6. **Quantization** — the highest-quality version that runs well; a standard-quality one
   (≤ 5.8 bits/weight) when every version needs system memory. Never the lowest-bit file
   just because it is faster. Any version can still be downloaded.
7. **Context** — only lengths that fit in memory and are within the trained length are
   offered, and none is called verified. Configured capacity is shown separately from
   filled context (`context_curve`).

## Speed estimates and their confidence

| Label | When |
|---|---|
| CALIBRATED ESTIMATE | a verified benchmark of the same architecture exists on this hardware (scaled by the cost ratio); "LOW CONFIDENCE" if from a different model, few points, or a documented (not benchmark-verified) run |
| ANALYTICAL ESTIMATE · LOW CONFIDENCE | model structure and hardware limits only |
| NO ESTIMATE | the GPU's bandwidth is not known and nothing comparable was measured |

Every pre-download number carries `stage: PREDICTED` and `kind: PREDICTED`. The word
MEASURED never appears on a predicted speed.

**Anchored on a real run (2026-11-25, reference machine):** Qwen3.6-35B-A3B with its 256
experts in system memory ran in LM Studio at about 30–40 tokens/s decode and about 800
tokens/s prefill. The CPU rates and the CPU/GPU overlap were set from that one run, and
`test_moe_with_experts_in_ram_is_predicted_at_the_measured_speed` keeps the model's band
around it (today: decode 23–52, prefill 365–1,462 for Q4_K_M). One run on one machine: the
band is wide on purpose and a local Auto Optimize replaces it.

## What a real repository looks like (all found live, all covered by tests)

- The smallest `.gguf` can be **imatrix calibration data** or a **vision projector**.
  A file's own header decides (`general.type`); such files are listed, never analysed as
  the model.
- A repository holds **several models**: quantizations, an **MTP / DFlash draft**, a BF16
  split. Files are grouped into model families by name (display grouping only); a draft
  model is never taken for the repository's model, and drafts are not measured.
- Files live in **sub-folders** (`BF16/…`); downloads accept them with every path segment
  validated.
- A split's first shard can be **11 MB of header and no tensors**, the other shards holding
  the tensors without declaring an architecture: the first shard is read for metadata and,
  only then, the largest for tensors. Otherwise exactly one shard header is read; the other
  shards' sizes come from the manifest (`expand_split`, labelled "first-shard").
- Current models have **11–60 MB headers**, almost all tokenizer.

## Inkling 2 attention workspace (Priority 2)

`inkling2_loop` allocates a ~7.6 GiB compute buffer in llama.cpp b12631 (7,607.91 MiB
measured here; upstream issue #32910 reports 7.1–8.4 GiB on builds up to b12672). The
planner used to predict ~420 MiB. It now charges that measured floor
(`architecture_compute_buffers`), so on an 8 GiB card no GPU placement is reported as
fitting, and from 12 GiB a hybrid one is found. The installed build **predates** the fix:
PR #32740 merged as `239242322` on 2026-11-23 (GGML op only); the graph-side change
(#32883 / #33063 / #33065) is unmerged as of 2026-11-25. The exact composition of the
buffer is **not established**. Microbatch is an automatic tuning dimension in Auto Optimize.

## Compatibility verdicts (Phase 12)

| Internal code | Shown as | Meaning |
|---|---|---|
| SUPPORTED_GOOD_FIT | GOOD FIT | every weight on the GPU, with room for the context |
| SUPPORTED_HYBRID | HYBRID | runs with some weights in system memory (or on the CPU) |
| SUPPORTED_SLOW_EXPECTED | SLOW EXPECTED | runs; even the optimistic speed is under 5 tokens/s |
| RUNNABLE_WITH_MEMORY_RISK | WILL PAGE · VERY SLOW | runs only by paging (Windows shared GPU memory, or short system memory) |
| INSUFFICIENT_MEMORY | NOT SUPPORTED | no placement fits the computer's memory — the numbers are given |
| UNSUPPORTED_BACKEND | NOT SUPPORTED | the file is not a language model this backend runs |
| UNKNOWN | UNKNOWN / INSUFFICIENT METADATA | could not be established: architecture not listed, header unreadable, shards missing or inconsistent, hardware not detected |

Compatibility (can it run) and expected performance (how well) are separate questions: a slow
model is supported. NOT SUPPORTED is reserved for the two verified cases; everything else
that NIS could not establish says so. Labels are not based on total file size alone: they
come from the placement search over GPU memory, system memory, KV cache, compute buffers and
expert residency.

Split files: the shard set must be shown to form one complete artifact (every position
1..N present once, totals agreeing, the header's `split.count` and `split.no` agreeing with
the names, every size published, all shards read at one pinned revision). If it cannot, the
result is INSUFFICIENT METADATA and nothing is recommended for download.

## Prediction validation (Phase 12)

The Qwen3.6 check above is interpolation around a known measurement, not accuracy. Accuracy
is measured by `services/performance/validation.py`, **leave-one-model-out**: every
verified run is predicted from *other* models' runs on the same hardware only, then compared
with what was measured (absolute/median percentage error, whether the measured value lay in
the predicted band, false NOT SUPPORTED verdicts). It refuses to give a figure below 5 runs
of 3 distinct models and reports counts instead. `GET /api/prediction/validation` returns it;
the Find Models page shows its one-line statement. Every prediction also carries a confidence
class (NONE / LOW / MEDIUM) computed from how much comparable measurement exists — never
assumed, and never HIGH before the model has been measured here. Bands are plausible
ranges, not guaranteed bounds.

## Cache

Predictions are stored per (repository, revision, context, file, hardware fingerprint,
engine build, mode) for 7 days, capped at 600 entries; remote headers per (repository,
revision, file) for 7 days. A new revision of a repository, another context, other hardware
or a new prediction-model version recalculates.

## Limits (no claims made)

- Speed is an estimate with a wide band until a model is measured here. CPU rates come from
  one MoE run on one 8-core Zen 2 machine; laptop GPUs, AMD and Intel GPUs get no speed
  estimate (memory and fit still work).
- Split files: weight placement per layer is an approximation from one shard.
- CPU-only execution of `inkling2_loop` is charged the GPU workspace (upstream reports it
  even at `-ngl 0`); running with the GPU disabled is not modelled.
- A cold first analysis costs network time: about 10 s for four repositories; the same
  repositories answer instantly afterwards. A dropped connection or timeout is retried
  once; refusals are not. A redirect is only followed to an encrypted (or local) host.
- Cache keys include the amount of measured evidence, so a new benchmark changes
  predictions at once.
