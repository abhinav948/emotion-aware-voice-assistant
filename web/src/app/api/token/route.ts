import { AccessToken } from "livekit-server-sdk";
import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export async function GET(req: Request) {
  const { LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET } = process.env;
  if (!LIVEKIT_URL || !LIVEKIT_API_KEY || !LIVEKIT_API_SECRET) {
    return NextResponse.json({ error: "LiveKit env vars not set" }, { status: 500 });
  }
  const adaptive = new URL(req.url).searchParams.get("adaptive") !== "0";
  const id = crypto.randomUUID().slice(0, 8);
  const room = `session-${id}`;
  const at = new AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET, {
    identity: `user-${id}`,
    ttl: "15m",
    // agent reads this to switch adaptation on/off (for the A/B evaluation)
    metadata: JSON.stringify({ adaptive }),
  });
  at.addGrant({ room, roomJoin: true, canPublish: true, canPublishData: true, canSubscribe: true });
  return NextResponse.json({ url: LIVEKIT_URL, token: await at.toJwt(), room });
}
