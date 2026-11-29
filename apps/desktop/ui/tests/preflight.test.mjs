// Logic tests for the pre-download analysis shown in Find Models.
//
// A prediction is never a measurement: these tests pin the wording, the range display, and
// the filter and sort rules. Bundled with esbuild and run in Node's test runner (`npm test`).
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildSync } from "esbuild";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const outDir = mkdtempSync(join(tmpdir(), "nis-ui-test-"));
const bundle = join(outDir, "preflight.mjs");
buildSync({
  entryPoints: [join(here, "..", "src", "preflight.ts")], bundle: true, format: "esm", platform: "neutral",
  outfile: bundle, define: { "import.meta.env": "{}" }, logLevel: "silent",
});
const pf = await import(pathToFileURL(bundle).href);
test.after(() => rmSync(outDir, { recursive: true, force: true }));

const band = (low, value, high) => ({ low, value, high });
const row = (repo, analysis, downloads = null) => ({ repo_id: repo, downloads, preflight: analysis });
const ALL = { match: "all", maxSizeBytes: null, arch: null, quant: null };

// Every class the control plane emits for a pre-download speed estimate.
const ESTIMATES = [
  ["ANALYTICAL ESTIMATE", true, "ESTIMATE · LOW CONFIDENCE"],
  ["ANALYTICAL ESTIMATE", false, "ESTIMATE · LOW CONFIDENCE"],      // analytical is never better than low confidence
  ["CALIBRATED ESTIMATE", true, "ESTIMATE · LOW CONFIDENCE"],
  ["CALIBRATED ESTIMATE", false, "ESTIMATE · CALIBRATED"],
  ["UNAVAILABLE", true, "NO ESTIMATE"],
  [null, false, "NO ESTIMATE"],
];

test("a pre-download speed is always labelled an estimate, never a measurement", () => {
  for (const [provenance, low, text] of ESTIMATES) {
    const label = pf.estimateLabel(provenance, low);
    assert.equal(label.text, text, `${provenance} ${low}`);
    assert.doesNotMatch(label.text, /MEASUR|VERIF|EXACT/);
    assert.notEqual(label.cls, "prov-measured", `${provenance} must not wear the measured colour`);
  }
  // Even a backend that wrongly said "measured" for a prediction is not shown as one.
  assert.doesNotMatch(pf.estimateLabel("MEASURED", false).text, /MEASUR/);
});

test("compatibility verdicts are said in plain words", () => {
  const pill = (v) => pf.verdictPill(v).text;
  assert.equal(pill("GOOD FIT"), "GOOD FIT");
  assert.equal(pill("HYBRID"), "HYBRID");
  assert.equal(pill("SLOW EXPECTED"), "SLOW EXPECTED");
  assert.equal(pill("NOT SUPPORTED"), "NOT SUPPORTED");
  assert.equal(pill("UNKNOWN"), "UNKNOWN");
  assert.equal(pill(null), "NOT CHECKED");
  assert.equal(pf.verdictPill("SOMETHING_NEW").text, "SOMETHING_NEW");
  // A model that merely runs slowly is not coloured as broken; one that cannot run is.
  assert.equal(pf.verdictPill("SLOW EXPECTED").cls, "warn");
  assert.equal(pf.verdictPill("NOT SUPPORTED").cls, "err");
  assert.equal(pf.verdictPill("UNKNOWN").cls, "muted");
});

test("each verdict has a headline a non-expert can act on", () => {
  for (const v of pf.VERDICTS) {
    const h = pf.verdictHeadline(v);
    assert.ok(h && h.length > 12 && !/verdict|feasib|placement/i.test(h), `${v}: ${h}`);
  }
  assert.equal(pf.verdictHeadline(null), "Not checked on this computer yet");
  assert.match(pf.verdictHeadline("SLOW EXPECTED"), /run.*slowly/);     // slow, not "cannot run"
  assert.match(pf.verdictHeadline("NOT SUPPORTED"), /Not able to run/);   // reserved for verified incompatibilities
});

test("execution modes are described by where the model runs", () => {
  assert.equal(pf.executionLabel("gpu"), "Entirely on the graphics card");
  assert.match(pf.executionLabel("experts-host") || "", /experts in system memory/);
  assert.equal(pf.executionLabel(null), null);
});

test("an estimate is shown as a range unless the uncertainty is narrow", () => {
  assert.equal(pf.bandText(band(122, 223, 305)), "122–305");
  assert.equal(pf.bandText(band(0.6, 1.0, 1.5)), "0.6–1.5");
  assert.equal(pf.bandText(band(48, 50, 52)), "≈ 50");                     // within 15 %: one figure
  assert.equal(pf.bandText(band(3405, 7492, 13623)), "3,405–13,623");
  // Nothing is invented where the evidence is missing or contradictory.
  assert.equal(pf.bandText(null), null);
  assert.equal(pf.bandText(band(null, 10, 20)), null);
  assert.equal(pf.bandText(band(10, 10, null)), null);
  assert.equal(pf.bandText(band(0, 0, 0)), null);
  assert.equal(pf.bandText(band(30, 20, 10)), null);
  assert.equal(pf.decodeText(null), null);
  assert.equal(pf.decodeText(band(1.2, 2.3, 3.8)), "1.2–3.8 tok/s");
});

test("memory and sizes are rendered in units people recognise, or not at all", () => {
  assert.equal(pf.gib(2832.9), "2.8 GiB");
  assert.equal(pf.gib(16633), "16 GiB");
  assert.equal(pf.gib(null), null);
  assert.equal(pf.downloadSizeText(null), "size unknown");
  assert.equal(pf.downloadSizeText(639446688), "609.8 MiB");                 // the app's own byte formatting
});

test("predicted settings are readable but optional", () => {
  assert.equal(pf.settingsText({ gpu_layers: 29, kv_k: "auto", kv_v: "auto", ubatch: 512 }), "29 layers on the GPU");
  assert.equal(pf.settingsText({ gpu_layers: 14, cpu_moe: true, moe_cache_mib: 512, kv_k: "q8_0", kv_v: "q8_0", ubatch: 128 }),
               "14 layers on the GPU · experts in system memory · 512 MiB expert cache · context cache q8_0 · microbatch 128");
  assert.equal(pf.settingsText({ gpu_layers: 0 }), "all layers on the CPU");
  assert.equal(pf.settingsText(null), null);
});

test("filters answer the questions a person actually asks", () => {
  const rows = [
    row("acme/good", { verdict: "GOOD FIT", file: { name: "a", size_bytes: 100, arch: "llama", quant: "Q8_0", mode: "gpu" }, cpu_capable: true, fits_selected_context: true }),
    row("acme/hybrid", { verdict: "HYBRID", file: { name: "b", size_bytes: 500, arch: "qwen3moe", quant: "Q4_K_M", mode: "experts-host" }, cpu_capable: true, fits_selected_context: true }),
    row("acme/slow", { verdict: "SLOW EXPECTED", file: { name: "c", size_bytes: 900, arch: "inkling2_loop", quant: "IQ4_NL", mode: "experts-host-hybrid" }, cpu_capable: false, fits_selected_context: false }),
    row("acme/unknown", { verdict: "UNKNOWN" }),
    row("acme/pending", null),
  ];
  const names = (f) => rows.filter((r) => pf.matches(r, f)).map((r) => r.repo_id);
  assert.equal(names(ALL).length, 5);
  assert.deepEqual(names({ ...ALL, match: "recommended" }), ["acme/good"]);
  assert.deepEqual(names({ ...ALL, match: "fits_gpu" }), ["acme/good"]);
  assert.deepEqual(names({ ...ALL, match: "gpu_and_ram" }), ["acme/hybrid", "acme/slow"]);
  assert.deepEqual(names({ ...ALL, match: "cpu" }), ["acme/good", "acme/hybrid"]);
  assert.deepEqual(names({ ...ALL, match: "context" }), ["acme/good", "acme/hybrid"]);
  assert.deepEqual(names({ ...ALL, maxSizeBytes: 600 }), ["acme/good", "acme/hybrid"]);
  assert.deepEqual(names({ ...ALL, arch: "qwen3moe" }), ["acme/hybrid"]);
  assert.deepEqual(names({ ...ALL, quant: "q4_k_m" }), ["acme/hybrid"]);
  // A row with no analysis never matches a question that needs one, and is not hidden by "all".
  assert.deepEqual(names({ ...ALL, maxSizeBytes: 600, match: "cpu" }), ["acme/good", "acme/hybrid"]);
  const f = pf.facets(rows);
  assert.deepEqual(f.arch, ["inkling2_loop", "llama", "qwen3moe"]);
  assert.deepEqual(f.quant, ["IQ4_NL", "Q4_K_M", "Q8_0"]);
});

test("sorting keeps performance apart from quality and never ranks unknown above known", () => {
  const rows = [
    row("acme/big-downloads", { verdict: "HYBRID", decode_tps: band(5, 12, 20), file: { name: "b", size_bytes: 900 } }, 50000),
    row("acme/fast", { verdict: "GOOD FIT", decode_tps: band(100, 200, 300), file: { name: "f", size_bytes: 400 } }, 300),
    row("acme/small", { verdict: "GOOD FIT", decode_tps: band(40, 60, 80), file: { name: "s", size_bytes: 50 } }, 9000),
    row("acme/no-estimate", { verdict: "GOOD FIT", decode_tps: null, file: { name: "n", size_bytes: null } }, 1),
    row("acme/pending", null, 999999),
  ];
  const ids = (s) => pf.sortResults(rows, s).map((r) => r.repo_id);
  assert.deepEqual(ids("fastest"), ["acme/fast", "acme/small", "acme/big-downloads", "acme/no-estimate", "acme/pending"]);
  assert.deepEqual(ids("size"), ["acme/small", "acme/fast", "acme/big-downloads", "acme/no-estimate", "acme/pending"]);
  // "best fit" orders by how well it runs; among equals the faster one; unanalysed rows last.
  assert.deepEqual(ids("recommended"), ["acme/fast", "acme/small", "acme/no-estimate", "acme/big-downloads", "acme/pending"]);
  assert.deepEqual(ids("downloads"), ["acme/pending", "acme/big-downloads", "acme/small", "acme/fast", "acme/no-estimate"]);
  assert.equal(rows[0].repo_id, "acme/big-downloads");                        // the input is not reordered
  // "Likely fastest" never puts the slow-but-fitting model above a faster one because of downloads.
  assert.notEqual(ids("fastest")[0], "acme/big-downloads");
});

test("every context the analysis offers is selectable, recommended ones marked (Phase 15)", () => {
  // Phase 15 B3: slow contexts stay selectable; `recommended` marks what fits memory.
  const options = [{ tokens: 4096, offered: true, recommended: true, feasible: true },
                   { tokens: 8192, offered: true, recommended: true, feasible: true },
                   { tokens: 16384, offered: true, recommended: true, feasible: true },
                   { tokens: 32768, offered: true, recommended: false, feasible: false,
                     reason: "predicted not to fit in memory with any placement tried" },
                   { tokens: 65536, offered: true, recommended: false, feasible: false, experimental: true,
                     reason: "beyond the model's trained context (16384 tokens): experimental" }];
  assert.deepEqual(pf.offeredContexts(options), [4096, 8192, 16384, 32768, 65536]);
  assert.deepEqual(pf.recommendedContexts(options), [4096, 8192, 16384]);
  assert.deepEqual(pf.offeredContexts(null), []);
  // A selectable wish is kept whatever its speed; the recommendation only steers a fresh view.
  assert.equal(pf.initialContext(32768, options), 32768);
  assert.equal(pf.initialContext(4096, options), 4096);
  assert.equal(pf.initialContext(32768, [{ tokens: 8192, offered: true, recommended: true }]), 8192);
  assert.equal(pf.initialContext(32768, []), 32768);
  // Warnings are attached to the option, not used to remove it.
  assert.match(pf.contextWarning(options, 65536), /trained context/);
  assert.match(pf.contextWarning(options, 32768), /not to fit/);
  assert.equal(pf.contextWarning(options, 8192), null);
  assert.equal(pf.contextLabel(4096), "4K");
  assert.equal(pf.contextLabel(262144), "256K");
  assert.deepEqual(pf.CONTEXT_CHOICES, [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]);
});

test("the context curve separates a configured context from a filled one", () => {
  const pts = pf.curvePoints([{ occupancy_tokens: 1024, decode: band(300, 328, 350) },
                              { occupancy_tokens: 8192, decode: band(120, 157, 200) }]);
  assert.deepEqual(pts.map((p) => p.tokens), [1024, 8192]);
  assert.equal(pf.bandText(pts[1].band), "120–200");
  assert.deepEqual(pf.curvePoints(null), []);
});

test("a model that runs only by paging is not shown as unsupported", () => {
  // Three different situations, three different words: slow, paging, cannot run.
  const paging = pf.verdictPill("PAGING EXPECTED");
  assert.equal(paging.text, "WILL PAGE · VERY SLOW");
  assert.notEqual(paging.cls, pf.verdictPill("NOT SUPPORTED").cls);       // paging is not the "broken" colour
  assert.equal(pf.verdictPill("NOT SUPPORTED").cls, "err");
  assert.equal(pf.verdictPill("INSUFFICIENT METADATA").cls, "muted");
  assert.match(pf.verdictHeadline("PAGING EXPECTED"), /paged memory/);
  assert.match(pf.verdictHeadline("NOT SUPPORTED"), /more memory than it has/);
  assert.match(pf.verdictHeadline("INSUFFICIENT METADATA"), /Not enough is known/);
  // Ranking for recommendations: a slow version is preferred over one that pages, which is
  // preferred over one about which nothing is known.
  const row = (repo, verdict) => ({ repo_id: repo, preflight: { verdict } });
  const order = pf.sortResults([row("r", "INSUFFICIENT METADATA"), row("p", "PAGING EXPECTED"),
                                row("n", "NOT SUPPORTED"), row("s", "SLOW EXPECTED")], "recommended").map((r) => r.repo_id);
  assert.deepEqual(order, ["s", "p", "r", "n"]);
  assert.deepEqual(pf.facets([row("r", "PAGING EXPECTED")]).arch, []);
});

test("confidence is stated from measured evidence, never assumed", () => {
  assert.equal(pf.confidenceText("NONE", "no measurement of a comparable model on this computer"),
               "no measured evidence: no measurement of a comparable model on this computer");
  assert.match(pf.confidenceText("LOW", "one measured model of this kind on this computer"), /^little measured evidence: /);
  assert.match(pf.confidenceText("MEDIUM", "5 measurements of 2 models"), /^some measured evidence: /);
  assert.equal(pf.confidenceText(null), "unknown evidence");
  // A pre-download estimate is never described as strong evidence, whatever a backend says.
  assert.doesNotMatch(pf.estimateLabel("CALIBRATED ESTIMATE", false).text, /MEASUR|GUARANTE/);
});
