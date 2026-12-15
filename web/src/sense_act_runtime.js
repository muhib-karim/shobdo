/**
 * Worker-safe zero-dependency ACT Early-Exit router for Shobdo Sense v2.0.
 * Routes the 10 Sense modes to Loop-2 (-50% FLOPs), Loop-3 (-25% FLOPs), or Loop-4 (full)
 * per EXP-INTERP-002, falling back cleanly to Loop-4 whenever sliced shards are unavailable.
 * License: Apache-2.0
 */

export const SENSE_ACT_MAX_LOOPS = 4;

export const SENSE_ACT_EXPECTED_SUMMARY = Object.freeze({
  sourceExperiment: "EXP-INTERP-002",
  modesEvaluated: 10,
  meanOptimalExitLoop: 3.2,
  meanRelativeEncoderFlops: 0.8,
  meanEncoderFlopsSavedPct: 20.0,
  meanEncoderSpeedupVsLoop4: 1.35,
});

export const SENSE_ACT_MODE_POLICY = Object.freeze({
  "<g2p>": Object.freeze({ targetLoop: 2, flopsSavedPct: 50.0, relativeFlops: 0.5, expectedSpeedup: 1.913, deltaCerPp: -6.93, regime: "early_converging" }),
  "<roman>": Object.freeze({ targetLoop: 2, flopsSavedPct: 50.0, relativeFlops: 0.5, expectedSpeedup: 1.983, deltaCerPp: -1.23, regime: "early_converging" }),
  "<norm>": Object.freeze({ targetLoop: 3, flopsSavedPct: 25.0, relativeFlops: 0.75, expectedSpeedup: 1.291, deltaCerPp: -5.31, regime: "deep_reasoning" }),
  "<fix>": Object.freeze({ targetLoop: 3, flopsSavedPct: 25.0, relativeFlops: 0.75, expectedSpeedup: 1.198, deltaCerPp: 0.0, regime: "deep_reasoning" }),
  "<register>": Object.freeze({ targetLoop: 3, flopsSavedPct: 25.0, relativeFlops: 0.75, expectedSpeedup: 1.725, deltaCerPp: -0.99, regime: "deep_reasoning" }),
  "<en>": Object.freeze({ targetLoop: 3, flopsSavedPct: 25.0, relativeFlops: 0.75, expectedSpeedup: 1.385, deltaCerPp: -0.9, regime: "deep_reasoning" }),
  "<dialect>": Object.freeze({ targetLoop: 4, flopsSavedPct: 0.0, relativeFlops: 1.0, expectedSpeedup: 1.0, deltaCerPp: 0.0, regime: "deep_reasoning" }),
  "<bn>": Object.freeze({ targetLoop: 4, flopsSavedPct: 0.0, relativeFlops: 1.0, expectedSpeedup: 1.0, deltaCerPp: 0.0, regime: "deep_reasoning" }),
  "<mix>": Object.freeze({ targetLoop: 4, flopsSavedPct: 0.0, relativeFlops: 1.0, expectedSpeedup: 1.0, deltaCerPp: 0.0, regime: "deep_reasoning" }),
  "<punct>": Object.freeze({ targetLoop: 4, flopsSavedPct: 0.0, relativeFlops: 1.0, expectedSpeedup: 1.0, deltaCerPp: 0.0, regime: "deep_reasoning" }),
});

const nowMs = () => (typeof globalThis.performance?.now === "function" ? globalThis.performance.now() : Date.now());

function isEngineAvailable(engine) {
  if (!engine || typeof engine.run !== "function") return false;
  if (typeof engine.isLoaded === "function") return Boolean(engine.isLoaded());
  return !("ready" in engine && engine.ready === false) && !("loaded" in engine && engine.loaded === false);
}

export function estimateActFlopsSavedPct(executedLoops, maxLoops = SENSE_ACT_MAX_LOOPS) {
  const maxL = Math.max(1, Math.trunc(Number(maxLoops) || SENSE_ACT_MAX_LOOPS));
  const execL = Math.min(maxL, Math.max(1, Math.trunc(Number(executedLoops) || maxL)));
  return Math.round(((maxL - execL) / maxL) * 1000) / 10;
}

export function selectActExitLoop(mode, opts = {}) {
  const maxLoops = Math.max(1, Math.trunc(Number(opts.maxLoops) || SENSE_ACT_MAX_LOOPS));
  const minLoop = Math.min(maxLoops, Math.max(1, Math.trunc(Number(opts.minLoop) || 1)));
  const policy = opts.policy || SENSE_ACT_MODE_POLICY;

  let target = maxLoops;
  if (opts.forceFullDepth) {
    target = maxLoops;
  } else if (opts.forceLoop != null) {
    target = Math.trunc(Number(opts.forceLoop)) || maxLoops;
  } else if (typeof mode === "string" && Object.prototype.hasOwnProperty.call(policy, mode)) {
    const entry = policy[mode];
    target = typeof entry === "number" ? entry : Number(entry?.targetLoop ?? maxLoops);
  }
  target = Math.min(maxLoops, Math.max(minLoop, Math.trunc(target) || maxLoops));

  if (opts.availableLoops != null) {
    const avail = Array.from(opts.availableLoops, (v) => Math.trunc(Number(v)))
      .filter((v) => Number.isFinite(v) && v >= minLoop && v <= maxLoops)
      .sort((a, b) => a - b);
    if (avail.length === 0) return maxLoops;
    const hit = avail.find((loop) => loop >= target);
    return hit !== undefined ? hit : avail[avail.length - 1];
  }
  return target;
}

export class SenseActRouter {
  constructor({ loop4Engine, loop3Engine = null, loop2Engine = null, maxLoops = SENSE_ACT_MAX_LOOPS, policy = SENSE_ACT_MODE_POLICY } = {}) {
    if (!loop4Engine || typeof loop4Engine.run !== "function") {
      throw new TypeError("SenseActRouter requires a loop4Engine with a run() method");
    }
    this.maxLoops = Math.max(1, Math.trunc(Number(maxLoops) || SENSE_ACT_MAX_LOOPS));
    this.policy = policy;
    this.engines = new Map([[this.maxLoops, loop4Engine]]);
    if (loop3Engine) this.engines.set(3, loop3Engine);
    if (loop2Engine) this.engines.set(2, loop2Engine);
    this.lastActPolicy = null;
    this.stats = { calls: 0, earlyExits: 0, fallbacks: 0 };
  }

  registerEngine(loop, engine) {
    const idx = Math.trunc(Number(loop));
    if (!Number.isFinite(idx) || idx < 1 || idx > this.maxLoops) {
      throw new RangeError(`ACT loop index must be in 1..${this.maxLoops}, got ${loop}`);
    }
    if (engine == null) {
      if (idx !== this.maxLoops) this.engines.delete(idx);
      return;
    }
    if (typeof engine.run !== "function") throw new TypeError(`Engine for loop ${idx} must implement run()`);
    this.engines.set(idx, engine);
  }

  availableLoops() {
    const out = [];
    for (const [loop, eng] of this.engines.entries()) {
      if (loop === this.maxLoops || isEngineAvailable(eng)) out.push(loop);
    }
    return out.sort((a, b) => a - b);
  }

  resolveRoute(mode, opts = {}) {
    const base = { ...opts, maxLoops: this.maxLoops, policy: this.policy };
    const targetLoop = selectActExitLoop(mode, { ...base, availableLoops: null });
    const executedLoops = selectActExitLoop(mode, { ...base, availableLoops: this.availableLoops() });
    const engine = this.engines.get(executedLoops) || this.engines.get(this.maxLoops);
    return { mode, targetLoop, executedLoops, engine };
  }

  async run(text, mode, opts = {}) {
    const t0 = nowMs();
    const route = this.resolveRoute(mode, opts);
    let executedLoops = route.executedLoops;
    let result;
    try {
      result = await route.engine.run(text, mode, opts);
    } catch (err) {
      if (executedLoops < this.maxLoops && opts.fallbackOnError !== false) {
        executedLoops = this.maxLoops;
        this.stats.fallbacks += 1;
        result = await this.engines.get(this.maxLoops).run(text, mode, opts);
      } else {
        throw err;
      }
    }
    const wallMs = Math.round(Math.max(0, nowMs() - t0) * 1000) / 1000;
    const earlyExited = executedLoops < this.maxLoops;
    const flopsSavedPct = estimateActFlopsSavedPct(executedLoops, this.maxLoops);
    const actPolicy = { mode, targetLoop: route.targetLoop, executedLoops, earlyExited, flopsSavedPct, wallMs };
    this.stats.calls += 1;
    if (earlyExited) this.stats.earlyExits += 1;
    this.lastActPolicy = actPolicy;
    return { ...(result && typeof result === "object" ? result : { output: result }), actPolicy };
  }
}
