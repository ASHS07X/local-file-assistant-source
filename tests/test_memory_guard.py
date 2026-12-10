import pytest

import main


@pytest.mark.parametrize(
    "credential",
    [
        "API_KEY=sample-secret-value",
        "password: hidden-value",
        "Bearer abcdefghijklmnop",
        "sk-abcdefghijklmnopqr",
        "-----BEGIN PRIVATE KEY-----",
    ],
)
def test_memory_creation_rejects_credentials(app_client, credential):
    response = app_client.post("/memory", json={"content": credential})
    assert response.status_code == 400
    assert "Credentials" in response.json()["detail"]
    assert app_client.get("/memory").json()["memories"] == []


def test_memory_edit_rejects_credentials(app_client):
    created = app_client.post("/memory", json={"content": "I like Python"})
    memory_id = created.json()["memories"][0]["id"]

    response = app_client.patch(
        f"/memory/{memory_id}", json={"content": "API_KEY=sample-secret-value"}
    )

    assert response.status_code == 400
    assert app_client.get("/memory").json()["memories"][0]["content"] == "I like Python"


def test_old_credential_memory_is_flagged_and_not_removed(app_client):
    conn = main.connect_db()
    conn.execute(
        "INSERT INTO memories (content, normalized_content, category) VALUES (?, ?, ?)",
        ("API_KEY=sample-secret-value", "api_key=sample-secret-value", "fact"),
    )
    conn.commit()
    conn.close()

    memory = app_client.get("/memory").json()["memories"][0]
    assert memory["credential_like"] is True
    assert "API_KEY=" in memory["content"]
    conn = main.connect_db()
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    conn.close()

    deleted = app_client.delete(f"/memory/{memory['id']}")
    assert deleted.status_code == 200
    assert deleted.json()["memories"] == []


def test_extraction_skips_credential_source_without_calling_ollama(app_client, monkeypatch):
    chat_id = main.create_chat()
    main.save_message(chat_id, "user", "API_KEY=sample-secret-value")
    main.save_message(chat_id, "assistant", "I cannot store that.")

    def unexpected_call(*args, **kwargs):
        pytest.fail("Credential-bearing source text must not be sent for extraction.")

    monkeypatch.setattr(main.requests, "post", unexpected_call)
    response = app_client.post(
        "/memory/extract",
        json={"chat_id": chat_id, "message": "API_KEY=sample-secret-value"},
    )

    assert response.status_code == 200
    assert response.json() == {"saved": [], "sensitive": []}


def test_extraction_discards_credential_candidates(app_client, fake_ollama, monkeypatch):
    chat_id = main.create_chat()
    main.save_message(chat_id, "user", "I am studying data science and like Python.")
    main.save_message(chat_id, "assistant", "Good to know.")
    class ExtractionResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "message": {
                    "content": (
                        '{"safe":[{"fact":"API_KEY=sample-secret-value"},'
                        '{"fact":"I like Python"}],'
                        '"sensitive":["password: hidden-value"]}'
                    )
                }
            }

    # Replace the summary-shaped fake response with the model's extraction result.
    monkeypatch.setattr(main.requests, "post", lambda *args, **kwargs: ExtractionResponse())
    response = app_client.post(
        "/memory/extract",
        json={"chat_id": chat_id, "message": "I am studying data science and like Python."},
    )

    assert response.status_code == 200
    assert response.json()["saved"] == ["I like Python"]
    assert response.json()["sensitive"] == []
    assert [item["content"] for item in app_client.get("/memory").json()["memories"]] == ["I like Python"]
