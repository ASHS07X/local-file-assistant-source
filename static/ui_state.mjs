export function ollamaStatusFor(status, modelCount = 0) {
    if (status === "offline") {
        return { state: "offline", topbar: "OLLAMA OFFLINE", label: "Local AI offline" };
    }
    if (modelCount > 0) {
        return { state: "online", topbar: "LOCAL MODEL ONLINE", label: "Local AI online" };
    }
    return { state: "empty", topbar: "NO LOCAL MODEL", label: "No local model installed" };
}

export class ChatLoadGate {
    #requestId = 0;

    begin() {
        this.#requestId += 1;
        return this.#requestId;
    }

    isCurrent(requestId) {
        return requestId === this.#requestId;
    }
}

export async function fetchChatMessages(chatId, fetcher = fetch) {
    const response = await fetcher(`/chats/${chatId}/messages`);
    if (!response.ok) throw new Error("Unable to open this local chat.");
    return response.json();
}

export async function openChatSafely(
    chatId,
    gate,
    { fetcher = fetch, onLoaded = () => {}, onError = () => {} } = {},
) {
    const requestId = gate.begin();
    let chatMessages;
    try {
        chatMessages = await fetchChatMessages(chatId, fetcher);
    } catch (error) {
        if (gate.isCurrent(requestId)) onError(error);
        return false;
    }
    if (!gate.isCurrent(requestId)) return false;
    onLoaded(chatMessages);
    return true;
}
