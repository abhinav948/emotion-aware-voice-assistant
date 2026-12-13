import type { EmotionState } from "./protocol";

/** MediaPipe Face Landmarker blendshape name -> score (0..1). */
export type Blendshapes = Record<string, number>;

export interface FrameSignal {
  /** Raw per-state evidence for one frame, each 0..1. */
  scores: Record<Exclude<EmotionState, "neutral">, number>;
}

const g = (b: Blendshapes, k: string) => b[k] ?? 0;
const avg = (b: Blendshapes, l: string, r: string) => (g(b, l) + g(b, r)) / 2;
const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
// Map a raw blendshape value in [lo, hi] to 0..1.
const ramp = (x: number, lo: number, hi: number) => clamp01((x - lo) / (hi - lo));

/**
 * Turn one frame of blendshapes into per-state evidence.
 * Thresholds are starting points -- tune them against your own face in /debug.
 * `yaw` is optional head yaw in radians (from facialTransformationMatrixes).
 */
export function scoreFrame(b: Blendshapes, yaw = 0): FrameSignal {
  const smile = avg(b, "mouthSmileLeft", "mouthSmileRight");
  const browDown = avg(b, "browDownLeft", "browDownRight");
  const browInnerUp = g(b, "browInnerUp");
  const press = avg(b, "mouthPressLeft", "mouthPressRight");
  const frown = avg(b, "mouthFrownLeft", "mouthFrownRight");
  const squint = avg(b, "eyeSquintLeft", "eyeSquintRight");
  const gazeSideways = Math.max(
    avg(b, "eyeLookOutLeft", "eyeLookInRight"),
    avg(b, "eyeLookInLeft", "eyeLookOutRight"),
  );
  const gazeDown = avg(b, "eyeLookDownLeft", "eyeLookDownRight");

  const lookAway = Math.max(ramp(Math.abs(yaw), 0.3, 0.6), ramp(gazeSideways, 0.35, 0.7), ramp(gazeDown, 0.5, 0.8));

  return {
    scores: {
      confused: clamp01(ramp(browInnerUp, 0.2, 0.55) * (1 - ramp(browDown, 0.3, 0.6)) + 0.15 * ramp(g(b, "mouthShrugUpper"), 0.2, 0.5)),
      frustrated: clamp01(0.5 * ramp(browDown, 0.25, 0.6) + 0.25 * ramp(press, 0.2, 0.5) + 0.15 * ramp(frown, 0.15, 0.4) + 0.1 * ramp(squint, 0.3, 0.6)),
      engaged: ramp(smile, 0.25, 0.6),
      distracted: lookAway,
    },
  };
}

export interface Classification {
  state: EmotionState;
  confidence: number;
}

const NEUTRAL_FLOOR = 0.35; // below this evidence, call it neutral

/** Pick a state from (smoothed) evidence. */
export function classify(scores: FrameSignal["scores"]): Classification {
  const entries = Object.entries(scores) as [Exclude<EmotionState, "neutral">, number][];
  entries.sort((a, b) => b[1] - a[1]);
  const [top, topScore] = entries[0];
  const second = entries[1][1];
  if (topScore < NEUTRAL_FLOOR) return { state: "neutral", confidence: clamp01(1 - topScore / NEUTRAL_FLOOR) };
  // confidence rises with absolute evidence and with the margin over the runner-up
  return { state: top, confidence: clamp01(0.6 * topScore + 0.4 * (topScore - second)) };
}

interface Sample {
  t: number;
  scores: FrameSignal["scores"];
}

/**
 * Rolling-window smoother: averages evidence over `windowMs` (so one frame can't flip
 * the state) and applies hysteresis (a new state must beat the current one by `margin`).
 */
export class EmotionSmoother {
  private samples: Sample[] = [];
  private current: Classification = { state: "neutral", confidence: 1 };

  constructor(
    private windowMs = 2500,
    private margin = 0.08,
  ) {}

  push(t: number, signal: FrameSignal): Classification {
    this.samples.push({ t, scores: signal.scores });
    const cutoff = t - this.windowMs;
    while (this.samples.length && this.samples[0].t < cutoff) this.samples.shift();

    const mean = { confused: 0, frustrated: 0, engaged: 0, distracted: 0 };
    for (const s of this.samples) for (const k of Object.keys(mean) as (keyof typeof mean)[]) mean[k] += s.scores[k];
    for (const k of Object.keys(mean) as (keyof typeof mean)[]) mean[k] /= this.samples.length;

    const next = classify(mean);
    if (next.state !== this.current.state) {
      const curEvidence = this.current.state === "neutral" ? NEUTRAL_FLOOR : mean[this.current.state];
      const nextEvidence = next.state === "neutral" ? NEUTRAL_FLOOR : mean[next.state];
      if (nextEvidence < curEvidence + this.margin) {
        // not convincing enough -- keep current, refresh its confidence
        this.current = { state: this.current.state, confidence: this.current.state === "neutral" ? next.confidence : clamp01(mean[this.current.state]) };
        return this.current;
      }
    }
    this.current = next;
    return next;
  }

  /** No face in frame: strong distracted evidence. */
  pushNoFace(t: number): Classification {
    return this.push(t, { scores: { confused: 0, frustrated: 0, engaged: 0, distracted: 1 } });
  }

  reset() {
    this.samples = [];
    this.current = { state: "neutral", confidence: 1 };
  }
}
