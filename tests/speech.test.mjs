import assert from "node:assert/strict";
import test from "node:test";
import {
    prepareEnglishSpeechText,
    routeSpeechSegments,
    speechChunksForText,
    speechKindForText,
    speechSegmentsForText,
} from "../static/speech.mjs";

test("English pronunciation cleanup speaks B.Tech naturally and preserves decimals", () => {
    assert.match(prepareEnglishSpeechText("B.Tech and B. Tech"), /B tech and B tech/);
    assert.match(prepareEnglishSpeechText("Version 3.5; unknown XYZ."), /3\.5/);
    assert.match(prepareEnglishSpeechText("Version 3.5; unknown XYZ."), /XYZ/);
});

test("long English replies split at sentence and word boundaries after Markdown cleanup", () => {
    const chunks = speechChunksForText(
        "**First sentence.** Version 3.5 is ready. ```python\nsecret_code()\n``` " + "A clear final sentence. ".repeat(5),
        55,
    );
    assert.ok(chunks.length > 2);
    assert.ok(chunks.every((chunk) => chunk.length <= 55));
    assert.match(chunks.join(" "), /Version 3\.5 is ready/);
    assert.doesNotMatch(chunks.join(" "), /secret_code/);
});

test("long Tamil replies split at natural pauses without changing script", () => {
    const sentence = "வணக்கம் நண்பர்களே. இது ஒரு தெளிவான தமிழ் குரல் முன்னோட்டம்.";
    const chunks = speechChunksForText(`${sentence} `.repeat(6), 60, "tamil");
    assert.ok(chunks.length > 2);
    assert.ok(chunks.every((chunk) => chunk.length <= 60));
    assert.ok(chunks.every((chunk) => /[\u0B80-\u0BFF]/u.test(chunk)));
});

test("English-only replies route through the selected local English voice", () => {
    const routed = routeSpeechSegments("I am studying B.Tech and SQL.", {
        english_voice: "local-en-female",
        tamil_voice: "female",
        speech_rate: 1.15,
    });
    assert.equal(routed.kind, "english");
    assert.deepEqual(routed.segments.map(({ kind, voice, rate }) => ({ kind, voice, rate })), [
        { kind: "english", voice: "local-en-female", rate: 1.15 },
    ]);
});

test("Tamil-only replies route through the selected Tamil voice", () => {
    const routed = routeSpeechSegments("வணக்கம்! எப்படி இருக்கிறீர்கள்?", {
        tamil_voice: "female",
        speech_rate: 0.9,
    });
    assert.equal(routed.kind, "tamil");
    assert.deepEqual(routed.segments.map(({ kind, voice, rate }) => ({ kind, voice, rate })), [
        { kind: "tamil", voice: "female", rate: 0.9 },
    ]);
});

test("mixed Tamil and English are split into voice-specific sections", () => {
    const routed = routeSpeechSegments("வணக்கம்! Welcome to Local File Assistant.", {
        english_voice: "local-en",
        tamil_voice: "male",
        speech_rate: 1,
    });
    assert.equal(routed.kind, "mixed");
    assert.deepEqual(routed.segments.map((segment) => segment.kind), ["tamil", "english"]);
    assert.deepEqual(routed.segments.map((segment) => segment.voice), ["male", "local-en"]);
});

test("Tanglish replies remain on screen without speech", () => {
    assert.equal(speechKindForText("Vanakkam, naan Sample User"), "tanglish");
    assert.deepEqual(speechSegmentsForText("Vanakkam, naan Sample User").segments, []);
});
