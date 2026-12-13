"use client";
import { useState } from "react";
import Conversation from "@/components/Conversation";

export default function Home() {
  const [mode, setMode] = useState<"adaptive" | "baseline" | null>(null);
  if (mode) return <Conversation adaptive={mode === "adaptive"} />;
  return (
    <main className="consent">
      <h1>Talk to a voice assistant that notices how you feel</h1>
      <p>
        To adapt its tone, the assistant needs your <b>camera</b> and <b>microphone</b>.
      </p>
      <ul>
        <li>
          Your video <b>never leaves your browser</b>: face analysis runs locally.
        </li>
        <li>Only a small label (for example &ldquo;confused, 72%&rdquo;) is sent to the server.</li>
        <li>
          Your voice is streamed to the speech and language services to hold the conversation. Each turn&rsquo;s detected
          emotion, style and latency is logged.
        </li>
      </ul>
      <div className="row">
        <button onClick={() => setMode("adaptive")}>Allow &amp; start (adaptive)</button>
        <button className="ghost" onClick={() => setMode("baseline")}>
          Start without adaptation
        </button>
      </div>
    </main>
  );
}
