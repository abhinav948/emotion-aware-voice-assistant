import { describe, expect, it } from "vitest";
import { EmotionSmoother, scoreFrame, classify } from "./emotion";

const smile = { mouthSmileLeft: 0.8, mouthSmileRight: 0.8 };
const frown = { browDownLeft: 0.7, browDownRight: 0.7, mouthPressLeft: 0.5, mouthPressRight: 0.5 };
const puzzled = { browInnerUp: 0.7 };

describe("scoreFrame/classify", () => {
  it("detects a smile as engaged", () => expect(classify(scoreFrame(smile).scores).state).toBe("engaged"));
  it("detects brows down + pressed lips as frustrated", () => expect(classify(scoreFrame(frown).scores).state).toBe("frustrated"));
  it("detects raised inner brows as confused", () => expect(classify(scoreFrame(puzzled).scores).state).toBe("confused"));
  it("detects a turned head as distracted", () => expect(classify(scoreFrame({}, 0.7).scores).state).toBe("distracted"));
  it("calls a blank face neutral", () => expect(classify(scoreFrame({}).scores).state).toBe("neutral"));
});

describe("EmotionSmoother", () => {
  it("is not flipped by a single frame", () => {
    const s = new EmotionSmoother();
    let t = 0;
    for (; t < 2000; t += 66) s.push(t, scoreFrame({}));
    const out = s.push(t, scoreFrame(smile));
    expect(out.state).toBe("neutral");
  });
  it("switches after sustained evidence", () => {
    const s = new EmotionSmoother();
    let out = s.push(0, scoreFrame({}));
    for (let t = 66; t < 4000; t += 66) out = s.push(t, scoreFrame(smile));
    expect(out.state).toBe("engaged");
  });
  it("treats no face as distracted after a moment", () => {
    const s = new EmotionSmoother();
    let out = s.push(0, scoreFrame(smile));
    for (let t = 66; t < 4000; t += 66) out = s.pushNoFace(t);
    expect(out.state).toBe("distracted");
  });
});
