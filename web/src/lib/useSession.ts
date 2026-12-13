"use client";
import { useCallback, useRef, useState } from "react";
import { RemoteTrackPublication, Room, RoomEvent, Track } from "livekit-client";
import { TOPIC_AGENT_TURN, TOPIC_FACE, type AgentTurnMessage, type FaceStateMessage } from "./protocol";

export type Phase = "idle" | "connecting" | "live" | "error";

export function useSession() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState<string>();
  const [lastTurn, setLastTurn] = useState<AgentTurnMessage>();
  const [agentStream, setAgentStream] = useState<MediaStream>();
  const room = useRef<Room | undefined>(undefined);
  const lastSent = useRef<{ state: string; t: number }>({ state: "", t: 0 });

  const connect = useCallback(async (adaptive: boolean) => {
    setPhase("connecting");
    setError(undefined);
    try {
      const r = await fetch(`/api/token?adaptive=${adaptive ? 1 : 0}`);
      const { url, token, error } = await r.json();
      if (error) throw new Error(error);
      const rm = new Room({ adaptiveStream: true, dynacast: true });
      rm.on(RoomEvent.TrackSubscribed, (track) => {
        if (track.kind !== Track.Kind.Audio) return;
        const el = track.attach(); // plays the agent's voice
        document.body.appendChild(el);
        setAgentStream(new MediaStream([track.mediaStreamTrack]));
      });
      rm.on(RoomEvent.DataReceived, (payload, _p, _k, topic) => {
        if (topic !== TOPIC_AGENT_TURN) return;
        setLastTurn(JSON.parse(new TextDecoder().decode(payload)));
      });
      rm.on(RoomEvent.Disconnected, () => setPhase("idle"));
      await rm.connect(url, token);
      await rm.localParticipant.setMicrophoneEnabled(true);
      room.current = rm;
      setPhase("live");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setPhase("error");
    }
  }, []);

  /** Send the face state: on change, and as a 1 Hz heartbeat. */
  const sendFaceState = useCallback((msg: FaceStateMessage) => {
    const rm = room.current;
    if (!rm || rm.state !== "connected") return;
    const l = lastSent.current;
    if (msg.state === l.state && msg.t - l.t < 1000) return;
    lastSent.current = { state: msg.state, t: msg.t };
    rm.localParticipant.publishData(new TextEncoder().encode(JSON.stringify(msg)), { topic: TOPIC_FACE, reliable: true });
  }, []);

  const disconnect = useCallback(() => {
    room.current?.disconnect();
    setAgentStream(undefined);
  }, []);

  return { phase, error, lastTurn, agentStream, connect, sendFaceState, disconnect };
}
