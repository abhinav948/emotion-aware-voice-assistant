// Wire format shared with agent/protocol notes in docs/architecture.md.
// Only emotion scores cross the network -- never video frames.

export type EmotionState = "confused" | "frustrated" | "engaged" | "distracted" | "neutral";
export type Style = "calm" | "cheerful" | "slow" | "reassuring" | "neutral";

export const TOPIC_FACE = "emotion.face";
export const TOPIC_AGENT_TURN = "agent.turn";

export interface FaceStateMessage {
  state: EmotionState;
  confidence: number; // 0..1
  t: number; // epoch ms on the client
}

export interface AgentTurnMessage {
  turnId: string;
  style: Style;
  state: EmotionState; // fused state the agent acted on
  confidence: number;
  reply: string;
}
