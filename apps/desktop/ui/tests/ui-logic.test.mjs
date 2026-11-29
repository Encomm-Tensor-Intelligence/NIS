// Logic tests for the helpers shared by the desktop screens.
//
// No browser and no extra dependency: the module is bundled with esbuild (already present
// through Vite) and loaded in Node's built-in test runner.  Run with `npm test`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildSync } from "esbuild";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const outDir = mkdtempSync(join(tmpdir(), "nis-ui-test-"));
const bundle = join(outDir, "api.mjs");
buildSync({
  entryPoints: [join(here, "..", "src", "api.ts")], bundle: true, format: "esm", platform: "neutral",
  outfile: bundle, define: { "import.meta.env": "{}" }, logLevel: "silent",
});
const ui = await import(pathToFileURL(bundle).href);
test.after(() => rmSync(outDir, { recursive: true, force: true }));

// Every provenance class the control plane emits. The first word is the class.
const PROVENANCE = [
  ["MEASURED(telemetry peak for this configuration)", "MEASURED"],
  ["MEASURED(backend-load-log)", "MEASURED"],
  ["MEASURED(live, sampled at request time)", "MEASURED"],
  ["MEASURED(previous load at this context, backend startup report)", "MEASURED"],
  ["MEASURED(client-boundaries; 1 SSE piece counted as 1 token)", "MEASURED"],
  ["MEASURED (timed here)", "MEASURED"],
  ["MEASURED (engine log)", "MEASURED"],
  ["measured", "MEASURED"],
  ["interpolated", "INTERPOLATED"],
  ["extrapolated-low-confidence", "EXTRAPOLATED · LOW CONF"],
  ["ESTIMATED(memory plan)", "ESTIMATED"],
  ["ESTIMATED(heuristic; loader report replaces it at runtime)", "ESTIMATED"],
  ["ESTIMATED(scaled from a measured load at another context)", "ESTIMATED"],
  ["CALCULATED(tensor bytes x loader placement rule)", "CALCULATED"],
  ["CALCULATED(hub-metadata)", "CALCULATED"],
  // Figures derived from a measurement are not themselves measurements.
  ["CALCULATED from measured prefill", "CALCULATED"],
  ["ESTIMATE from measured speed", "ESTIMATED"],
  ["UNAVAILABLE(no metadata)", "UNAVAILABLE"],
  ["unavailable(out-of-domain)", "UNAVAILABLE"],
];

test("a provenance label is the class named first, not any word inside the string", () => {
  for (const [text, label] of PROVENANCE) assert.equal(ui.provLabel(text).text, label, text);
  assert.equal(ui.provLabel(null).text, "UNAVAILABLE");
  assert.equal(ui.provLabel("").text, "UNAVAILABLE");
  assert.equal(ui.provLabel("something new").text, "SOMETHING NEW");   // unknown classes stay literal
});

test("a calculation is never dressed up as a measurement", () => {
  const measured = ui.provLabel("MEASURED (timed here)").cls;
  assert.notEqual(ui.provLabel("CALCULATED from measured prefill").cls, measured);
  assert.notEqual(ui.provLabel("ESTIMATE from measured speed").cls, measured);
  // A live sensor reading is a measurement (with a freshness hint), never a fifth label of its own.
  const live = ui.provLabel("MEASURED (live sample from nvml)");
  assert.equal(live.text, "MEASURED · LIVE");
  assert.equal(live.cls, measured);
  assert.equal(ui.telemetryProv({ status: "live", source: "nvml", value: 33 }), "MEASURED (live sample from nvml)");
  assert.equal(ui.telemetryProv({ status: "unavailable", source: "nvml", value: null }), null);
  assert.equal(ui.telemetryProv({ status: "live", source: "psutil", value: null }), null);
  assert.equal(ui.telemetryProv(null), null);
});

test("compatibility statuses are said in plain words", () => {
  const pill = (s) => ui.statusPill(s).text;
  assert.equal(pill("VERIFIED_LOCALLY"), "VERIFIED HERE");
  assert.equal(pill("SUPPORTED_UNTESTED"), "NOT TESTED HERE");
  assert.equal(pill("ACCESSORY"), "ACCESSORY");
  assert.equal(pill("NOT_INSTALLED"), "NOT INSTALLED");
  assert.equal(pill("NEVER_SEEN_BEFORE"), "NEVER_SEEN_BEFORE");
});

test("durations never round to zero and builds read as the engine names them", () => {
  assert.equal(ui.fmtSeconds(0.004), "<0.01");
  assert.equal(ui.fmtSeconds(0.5), "0.50");
  assert.equal(ui.fmtSeconds(12.34), "12.3");
  assert.equal(ui.fmtSeconds(null), "—");
  assert.equal(ui.buildLabel("12631"), "b12631");
  assert.equal(ui.buildLabel(12631), "b12631");
  assert.equal(ui.buildLabel("2026-11-22.5"), "2026-11-22.5");
  assert.equal(ui.buildLabel(null), "");
  assert.equal(ui.fmtTokens(4096), "4K");
  assert.equal(ui.fmtTokens(1536), "1,536");
  assert.equal(ui.fmtNum(1234.56), "1,234.6");
});

test("a vision projector is an accessory, never offered as a model", () => {
  const models = [
    { id: "a", artifact_kind: "gguf" }, { id: "b", artifact_kind: "ninfer" }, { id: "p", artifact_kind: "mmproj" },
  ];
  assert.deepEqual(ui.runnable(models).map((m) => m.id), ["a", "b"]);
  assert.deepEqual(ui.accessories(models).map((m) => m.id), ["p"]);
  assert.deepEqual(ui.runnable(null), []);
});

test("settings are described by what they do", () => {
  assert.equal(ui.describeConfig({ gpu_layers: null }, "llama.cpp"), "automatic GPU placement");
  // A missing value runs with the adapter default (999 = every layer), so it must not read "automatic".
  assert.equal(ui.describeConfig({}, "llama.cpp"), "all layers on the GPU");
  assert.equal(ui.describeConfig({}, "ninfer"), "default settings");
  assert.equal(ui.describeConfig({ gpu_layers: 999, flash_attn: "on", kv_k: "q8_0" }, "llama.cpp"),
               "all layers on the GPU, flash attention on, Q8_0 context cache");
  assert.equal(ui.describeConfig({ gpu_layers: 20, cpu_moe: true, moe_cache_mib: 512 }, "llama.cpp"),
               "20 GPU layers, model experts kept in system RAM, 512 MiB GPU expert cache");
  assert.equal(ui.describeConfig({ cpu_moe: true, expert_host_mib: 6144 }, "ninfer"),
               "experts in system RAM (6144 MiB held in RAM)");
  assert.equal(ui.betterWorse(12, true), "12% better");
  assert.equal(ui.betterWorse(-30, true), "30% worse");
  assert.equal(ui.betterWorse(1, true), "about the same");
  assert.equal(ui.betterWorse(null, true), "");
});
