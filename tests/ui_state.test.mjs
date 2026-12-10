import assert from "node:assert/strict";
import test from "node:test";
import {
    ChatLoadGate,
    fetchChatMessages,
    ollamaStatusFor,
    openChatSafely,
} from "../static/ui_state.mjs";

test("Ollama indicator distinguishes online, offline, and no models", () => {
    assert.deepEqual(ollamaStatusFor("online", 1), {
        state: "online", topbar: "LOCAL MODEL ONLINE", label: "Local AI online",
    });
    assert.deepEqual(ollamaStatusFor("offline", 0), {
        state: "offline", topbar: "OLLAMA OFFLINE", label: "Local AI offline",
    });
    assert.deepEqual(ollamaStatusFor("no-models", 0), {
        state: "empty", topbar: "NO LOCAL MODEL", label: "No local model installed",
    });
});

test("chat load gate ignores an older response after switching chats", () => {
    const gate = new ChatLoadGate();
    const first = gate.begin();
    const second = gate.begin();
    assert.equal(gate.isCurrent(first), false);
    assert.equal(gate.isCurrent(second), true);
});

test("chat message loader reports server and network failures", async () => {
    await assert.rejects(
        fetchChatMessages(7, async () => ({ ok: false })),
        /Unable to open this local chat/,
    );
    await assert.rejects(
        fetchChatMessages(7, async () => { throw new TypeError("offline"); }),
        /offline/,
    );
});

test("chat message loader returns messages on success", async () => {
    const data = [{ role: "user", content: "hello" }];
    const result = await fetchChatMessages(7, async () => ({ ok: true, json: async () => data }));
    assert.deepEqual(result, data);
});

test("failed chat load keeps the current view and exposes an error", async () => {
    const gate = new ChatLoadGate();
    const view = ["messages from the currently open chat"];
    let visibleError = "";
    const loaded = await openChatSafely(7, gate, {
        fetcher: async () => ({ ok: false }),
        onLoaded: (messages) => { view.splice(0, view.length, ...messages); },
        onError: (error) => { visibleError = error.message; },
    });
    assert.equal(loaded, false);
    assert.deepEqual(view, ["messages from the currently open chat"]);
    assert.equal(visibleError, "Unable to open this local chat.");
});

test("overlapping loads commit only the most recently selected chat", async () => {
    const gate = new ChatLoadGate();
    const pending = new Map();
    const fetcher = (url) => new Promise((resolve) => pending.set(url, resolve));
    const committed = [];
    const first = openChatSafely(1, gate, {
        fetcher,
        onLoaded: (messages) => committed.push(...messages),
    });
    const second = openChatSafely(2, gate, {
        fetcher,
        onLoaded: (messages) => committed.push(...messages),
    });
    pending.get("/chats/2/messages")({ ok: true, json: async () => ["chat 2"] });
    await second;
    pending.get("/chats/1/messages")({ ok: true, json: async () => ["chat 1"] });
    await first;
    assert.deepEqual(committed, ["chat 2"]);
});
