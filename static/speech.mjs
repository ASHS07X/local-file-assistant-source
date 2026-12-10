const tanglishMarkers = new Set([
    "aachu", "aagum", "apdi", "anga", "enakku", "enna", "ennaku", "epdi", "eppadi",
    "inga", "illa", "illai", "iruka", "irukku", "iruku", "konjam", "kooda", "maari",
    "naan", "nalla", "neenga", "pannunga", "panra", "panna", "panni", "romba", "sari",
    "seri", "solren", "solunga", "thaan", "dhaan", "unga", "venum", "venumna", "vaanga",
    "ponga", "irundhu",
]);

export function cleanSpeechText(text) {
    return String(text)
        .replace(/```[\s\S]*?```/g, " ")
        .replace(/`[^`]*`/g, " ")
        .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
        .replace(/https?:\/\/\S+/g, " ")
        .replace(/^\s{0,3}#{1,6}\s*/gm, "")
        .replace(/^\s*>\s?/gm, "")
        .replace(/[*_~]/g, "")
        .replace(/[|#]/g, " ")
        .replace(/\s+/g, " ")
        .trim();
}

export function prepareEnglishSpeechText(text) {
    let spokenText = cleanSpeechText(text);
    const pronunciationRules = [
        [/\bFastAPI\b/gi, "fast A P I"],
        [/\bB\s*\.?\s*Tech\b/gi, "B tech"],
        [/\bM\s*\.?\s*Tech\b/gi, "M tech"],
        [/\bCGPA\b/gi, "C G P A"],
        [/\bHTML\b/gi, "H T M L"],
        [/\bCSS\b/gi, "C S S"],
        [/\bAPI\b/gi, "A P I"],
        [/\bIoT\b/gi, "I O T"],
        [/\bGPT\b/gi, "G P T"],
        [/\bSQL\b/gi, "sequel"],
        [/\bAI\b/gi, "A I"],
    ];
    for (const [pattern, pronunciation] of pronunciationRules) {
        spokenText = spokenText.replace(pattern, pronunciation);
    }
    return spokenText;
}

export function speechChunksForText(text, maxCharacters = 420, language = "english") {
    const prepared = language === "tamil"
        ? cleanSpeechText(text)
        : prepareEnglishSpeechText(text);
    if (!prepared) return [];

    const sentences = prepared.split(/(?<=[.!?])\s+|(?<=[,;:])\s+/u).filter(Boolean);
    const chunks = [];
    let current = "";

    for (const sentence of sentences) {
        let remaining = sentence;
        while (remaining.length > maxCharacters) {
            let splitAt = remaining.lastIndexOf(" ", maxCharacters);
            if (splitAt < Math.floor(maxCharacters * 0.55)) {
                splitAt = remaining.indexOf(" ", maxCharacters);
            }
            if (splitAt < 0) splitAt = remaining.length;
            const piece = remaining.slice(0, splitAt).trim();
            if (piece) {
                if (current) chunks.push(current);
                chunks.push(piece);
                current = "";
            }
            remaining = remaining.slice(splitAt).trim();
        }

        if (!remaining) continue;
        const candidate = current ? `${current} ${remaining}` : remaining;
        if (candidate.length <= maxCharacters) current = candidate;
        else {
            if (current) chunks.push(current);
            current = remaining;
        }
    }

    if (current) chunks.push(current);
    return chunks;
}

export function speechSegmentsForText(text) {
    const readableText = cleanSpeechText(text);
    const words = readableText.toLowerCase().match(/[a-z]+/g) || [];
    if (words.some((word) => tanglishMarkers.has(word))) {
        return { kind: "tanglish", segments: [] };
    }

    const runs = readableText.match(/[\u0B80-\u0BFF]+|[^\u0B80-\u0BFF]+/gu) || [];
    const segments = [];
    for (const run of runs) {
        const kind = /[\u0B80-\u0BFF]/u.test(run) ? "tamil" : "english";
        if (kind === "english" && !/[a-z0-9]/i.test(run)) {
            if (segments.length) segments[segments.length - 1].text += run;
            continue;
        }
        const previous = segments[segments.length - 1];
        if (previous?.kind === kind) previous.text += run;
        else segments.push({ kind, text: run });
    }
    const spokenSegments = segments
        .map(({ kind, text: segmentText }) => ({ kind, text: segmentText.trim() }))
        .filter((segment) => segment.text);
    const kinds = new Set(spokenSegments.map((segment) => segment.kind));
    const kind = kinds.size > 1
        ? "mixed"
        : (spokenSegments[0]?.kind || "unsupported");
    return { kind, segments: spokenSegments };
}

export function speechKindForText(text) {
    return speechSegmentsForText(text).kind;
}

export function routeSpeechSegments(text, preferences = {}) {
    const plan = speechSegmentsForText(text);
    return {
        kind: plan.kind,
        segments: plan.segments.map((segment) => ({
            ...segment,
            voice: segment.kind === "tamil"
                ? (preferences.tamil_voice || "male")
                : (preferences.english_voice || ""),
            model_size: segment.kind === "tamil"
                ? (preferences.tamil_model_size || "1.4m")
                : undefined,
            rate: Number(preferences.speech_rate) || 1,
        })),
    };
}
