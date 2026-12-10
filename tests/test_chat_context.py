import requests

import main


def seed_exchanges(count):
    chat_id = main.create_chat("Long local conversation")
    for index in range(count):
        main.save_message(chat_id, "user", f"user-{index}")
        main.save_message(chat_id, "assistant", f"assistant-{index}")
    return chat_id


def test_long_chat_uses_cached_summary_and_recent_12_exchanges(app_client, fake_ollama):
    chat_id = seed_exchanges(20)

    prepared = main.prepare_chat_turn({"chat_id": chat_id, "message": "current question"})
    _, messages_for_ai, _, context_notice, _ = prepared
    prompt = "\n".join(message["content"] for message in messages_for_ai)

    assert context_notice == ""
    assert len(fake_ollama) == 1
    assert "Local summary of earlier turns." in prompt
    assert "user-0" not in prompt
    assert "user-8" in prompt
    assert "assistant-19" in prompt
    assert messages_for_ai[-1]["content"].endswith("Current user message:\ncurrent question")
    assert len(main.get_chat_history(chat_id)) == 41
    assert len(app_client.get(f"/chats/{chat_id}/messages").json()) == 41

    main.init_db()  # Simulate a restart while keeping the same local database.
    retry = main.prepare_chat_turn(
        {"chat_id": chat_id, "message": "current question", "mode": "retry"}
    )
    assert "Local summary of earlier turns." in "\n".join(
        message["content"] for message in retry[1]
    )
    assert len(fake_ollama) == 1


def test_summary_failure_uses_last_16_exchanges_and_returns_notice(app_client, monkeypatch):
    chat_id = seed_exchanges(22)

    def fail_summary(*args, **kwargs):
        raise requests.ConnectionError("Ollama is unavailable")

    monkeypatch.setattr(main, "resolve_model", lambda requested=None: "test-local-model")
    monkeypatch.setattr(main.requests, "post", fail_summary)
    _, messages_for_ai, _, notice, _ = main.prepare_chat_turn(
        {"chat_id": chat_id, "message": "current question"}
    )
    conversation = messages_for_ai[1:]
    prompt = "\n".join(message["content"] for message in conversation)

    assert notice == (
        "Older chat context could not be summarized, so only the last 16 exchanges "
        "were used for this reply."
    )
    assert len(conversation) == 33  # 16 pairs plus the current user message.
    assert "user-0" not in prompt
    assert "user-6" in prompt
    assert "assistant-21" in prompt
    assert len(main.get_chat_history(chat_id)) == 45
    assert main.get_chat_context_summary(chat_id) == ("", 0)


def test_deleting_chat_also_deletes_cached_summary(app_client):
    chat_id = seed_exchanges(1)
    main.store_chat_context_summary(chat_id, "Keep prior decisions.", 2)

    response = app_client.post("/chat-action", json={"chat_id": chat_id, "action": "delete"})

    assert response.status_code == 200
    assert main.get_chat_context_summary(chat_id) == ("", 0)
    assert app_client.get(f"/chats/{chat_id}/messages").status_code == 404


def test_calculator_bypasses_ollama_and_summary(app_client, monkeypatch):
    chat_id = seed_exchanges(20)

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Calculator requests must not call Ollama.")

    monkeypatch.setattr(main.requests, "post", unexpected_call)
    response = app_client.post(
        "/chat/stream", json={"chat_id": chat_id, "message": "= 6 * 7"}
    )

    assert response.status_code == 200
    assert "6 * 7 = 42" in response.text
    assert len(main.get_chat_history(chat_id)) == 42


def test_text_attachment_is_kept_in_chat_context(app_client):
    chat_id = main.create_chat()
    uploaded = app_client.post(
        f"/chats/{chat_id}/attachments",
        files={"files": ("notes.txt", b"Important local attachment text.", "text/plain")},
    )
    assert uploaded.status_code == 200
    attachment_id = uploaded.json()["attachments"][0]["id"]
    processed = app_client.post(
        f"/chats/{chat_id}/attachments/process",
        json={"attachments": [attachment_id], "request_id": "testprocess123"},
    )
    assert processed.status_code == 200
    assert "event: file_status" in processed.text
    main.save_message(chat_id, "user", "Summarize the attached notes.", [attachment_id])

    _, messages_for_ai, _, _, _ = main.prepare_chat_turn(
        {"chat_id": chat_id, "message": "Summarize the attached notes.", "mode": "retry"}
    )

    assert "Important local attachment text." in messages_for_ai[-1]["content"]
    assert "notes.txt" in messages_for_ai[-1]["content"]
