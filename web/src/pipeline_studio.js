/**
 * Unified Multimodal Pipeline Studio DAG planner & abortable executor:
 * 1) Live Dialect Voice Translator (Ear -> Sense <dialect> -> Voice)
 * 2) Document Reader (Read -> Sense <fix> -> Voice)
 * 3) Long-Form Audiobook Reader (Chunker -> Streaming Voice)
 * Worker-safe (no window/document). License: Apache-2.0
 */

export const PIPELINE_PRESETS = {
  dialect_translator: {
    id: "dialect_translator",
    title: "Live Dialect Voice Translator",
    stages: ["ear", "sense", "voice"],
    senseMode: "<dialect>",
  },
  document_reader: {
    id: "document_reader",
    title: "Document Reader (Camera/Image to Bangla Speech)",
    stages: ["read", "sense", "voice"],
    senseMode: "<fix>",
  },
  audiobook_reader: {
    id: "audiobook_reader",
    title: "Long-Form Offline Audiobook Reader",
    stages: ["norm", "voice"],
    senseMode: null,
  },
};

export function planPipelineDAG(presetId) {
  const preset = PIPELINE_PRESETS[presetId];
  if (!preset) throw new Error(`Unknown pipeline preset: ${presetId}`);
  return { ...preset, stages: [...preset.stages] };
}

export async function runAbortablePipeline(presetId, input, runners, { signal = null, onStage = null } = {}) {
  const dag = planPipelineDAG(presetId);
  let state = input;
  const timings = {};
  for (const stage of dag.stages) {
    if (signal?.aborted) throw new Error("ERR_ABORTED: Pipeline cancelled");
    const fn = runners[stage];
    if (typeof fn !== "function") throw new Error(`Missing runner for stage ${stage}`);
    const t0 = performance.now();
    state = await fn(state, { senseMode: dag.senseMode, signal });
    timings[stage] = Math.round((performance.now() - t0) * 10) / 10;
    onStage?.({ stage, ms: timings[stage], state });
  }
  return { preset: dag.id, output: state, timings };
}
