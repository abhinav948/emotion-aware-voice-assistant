"use client";
import { useEffect, useRef, useState } from "react";
import type { FaceLandmarker } from "@mediapipe/tasks-vision";
import { EmotionSmoother, scoreFrame, type Blendshapes, type Classification } from "./emotion";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// MediaPipe's WASM runtime logs harmless "INFO: ..." lines via console.error, which the
// Next.js dev overlay reports as errors. Drop only those.
let consolePatched = false;
function silenceMediaPipeInfo() {
  if (consolePatched || typeof window === "undefined") return;
  consolePatched = true;
  const orig = console.error.bind(console);
  console.error = (...args: unknown[]) => {
    if (typeof args[0] === "string" && args[0].startsWith("INFO:")) return;
    orig(...args);
  };
}

export interface FaceEmotion extends Classification {
  blendshapes: Blendshapes;
  faceVisible: boolean;
}

/** Runs MediaPipe on the given <video>. Frames never leave the browser. */
export function useFaceEmotion(video: HTMLVideoElement | null, onUpdate?: (e: FaceEmotion) => void) {
  const [emotion, setEmotion] = useState<FaceEmotion>({ state: "neutral", confidence: 1, blendshapes: {}, faceVisible: false });
  const cb = useRef(onUpdate);
  cb.current = onUpdate;

  useEffect(() => {
    if (!video) return;
    silenceMediaPipeInfo();
    let stop = false;
    let raf = 0;
    let landmarker: FaceLandmarker | undefined;
    const smoother = new EmotionSmoother();

    (async () => {
      const { FaceLandmarker, FilesetResolver } = await import("@mediapipe/tasks-vision");
      const fileset = await FilesetResolver.forVisionTasks(WASM);
      landmarker = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL, delegate: "GPU" },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });

      let lastVideoTime = -1;
      let lastEmit = 0;
      const loop = () => {
        if (stop) return;
        raf = requestAnimationFrame(loop);
        if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;
        const now = performance.now();
        const res = landmarker!.detectForVideo(video, now);
        const cats = res.faceBlendshapes?.[0]?.categories;
        let c: Classification;
        let blendshapes: Blendshapes = {};
        if (!cats) {
          c = smoother.pushNoFace(now);
        } else {
          for (const k of cats) blendshapes[k.categoryName] = k.score;
          const m = res.facialTransformationMatrixes?.[0]?.data;
          // yaw from the rotation part of the 4x4 column-major matrix
          const yaw = m ? Math.atan2(-m[2], Math.hypot(m[0], m[1])) : 0;
          c = smoother.push(now, scoreFrame(blendshapes, yaw));
        }
        if (now - lastEmit > 100) {
          lastEmit = now;
          const next = { ...c, blendshapes, faceVisible: !!cats };
          setEmotion(next);
          cb.current?.(next);
        }
      };
      loop();
    })().catch((e) => console.error("FaceLandmarker failed", e));

    return () => {
      stop = true;
      cancelAnimationFrame(raf);
      landmarker?.close();
    };
  }, [video]);

  return emotion;
}
