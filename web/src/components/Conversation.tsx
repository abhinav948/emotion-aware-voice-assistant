"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { useFaceEmotion, type FaceEmotion } from "@/lib/useFaceEmotion";
import { useSession } from "@/lib/useSession";

const LABEL: Record<string, string> = {
  confused: "Confused",
  frustrated: "Frustrated",
  engaged: "Engaged",
  distracted: "Distracted",
  neutral: "Neutral",
};

export default function Conversation({ adaptive }: { adaptive: boolean }) {
  const [video, setVideo] = useState<HTMLVideoElement | null>(null);
  const [camError, setCamError] = useState<string>();
  const session = useSession();
  const started = useRef(false);

  const onFace = useCallback(
    (e: FaceEmotion) => session.sendFaceState({ state: e.state, confidence: e.confidence, t: Date.now() }),
    [session.sendFaceState],
  );
  const face = useFaceEmotion(video, onFace);

  useEffect(() => {
    if (!video || started.current) return;
    started.current = true;
    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false })
      .then((s) => {
        video.srcObject = s;
        return video.play();
      })
      .then(() => session.connect(adaptive))
      .catch((e) => setCamError(e.message));
    return () => session.disconnect();
  }, [video]); // eslint-disable-line react-hooks/exhaustive-deps

  const shown = session.lastTurn?.style ?? "neutral";
  return (
    <main className="stage">
      <div className="orb" data-style={shown}>
        <span>{shown}</span>
      </div>
      <aside className="hud">
        <video ref={setVideo} muted playsInline className="selfie" />
        <div className="badge" data-state={face.state}>
          {face.faceVisible ? LABEL[face.state] : "No face"} · {(face.confidence * 100).toFixed(0)}%
        </div>
        <div className="meta">
          mode: {adaptive ? "adaptive" : "baseline"} · style: {shown}
          {session.phase !== "live" && ` · ${session.phase}`}
        </div>
        {session.lastTurn && <p className="reply">{session.lastTurn.reply}</p>}
        {(camError || session.error) && <p className="err">{camError ?? session.error}</p>}
        <details>
          <summary>Raw blendshapes</summary>
          <pre>
            {Object.entries(face.blendshapes)
              .filter(([, v]) => v > 0.15)
              .sort((a, b) => b[1] - a[1])
              .slice(0, 12)
              .map(([k, v]) => `${k.padEnd(22)}${v.toFixed(2)}`)
              .join("\n")}
          </pre>
        </details>
      </aside>
    </main>
  );
}
