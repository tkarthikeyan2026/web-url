import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routes import api as api_routes
from app.services.llm.base import LLMConnectionError

client = TestClient(app)
JOB_ID = "faa65a174b0946b0bf25cf74c9921dbb"


def install_ready_job(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api_routes,
        "_load_existing_job",
        lambda _job_id: {
            "job_id": JOB_ID,
            "website_url": "https://example.com/",
            "status": "completed",
            "pages": [{"title": "Example Website"}],
        },
    )
    monkeypatch.setattr(
        api_routes,
        "load_processing_metadata",
        lambda _job_id: {"processing_status": "completed"},
    )
    monkeypatch.setattr(
        api_routes,
        "get_vector_index_status",
        lambda _job_id: {"index_status": "ready"},
    )


def test_conversation_create_list_get_send_and_delete(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("WEBMIND_CONVERSATIONS_DIR", str(tmp_path))
    install_ready_job(monkeypatch)
    answer_calls: list[tuple[str, str]] = []

    def answer_question(job_id: str, question: str) -> dict:
        answer_calls.append((job_id, question))
        return {
            "answer": "The website describes its services. [S1]",
            "answer_status": "answered",
            "sources": [
                {
                    "page_title": "Services",
                    "page_url": "https://example.com/services",
                }
            ],
            "model": "local-test-model",
            "retrieved_passages": 1,
        }

    monkeypatch.setattr(api_routes, "answer_question", answer_question)

    create_response = client.post(
        "/api/conversations",
        json={"job_id": JOB_ID},
    )
    assert create_response.status_code == 201
    created = create_response.json()
    conversation_id = created["conversation_id"]
    assert created["website_url"] == "https://example.com/"
    assert created["website_title"] == "Example Website"
    assert created["messages"] == []

    send_response = client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"message": "What services are described?"},
    )
    assert send_response.status_code == 200
    conversation = send_response.json()["conversation"]
    assert [message["role"] for message in conversation["messages"]] == [
        "user",
        "assistant",
    ]
    assert conversation["messages"][1]["sources"][0]["page_url"] == (
        "https://example.com/services"
    )
    assert conversation["messages"][1]["content"] == (
        "The website describes its services. [S1]"
    )
    assert conversation["conversation_title"] == "What services are described?"
    assert answer_calls == [(JOB_ID, "What services are described?")]

    list_response = client.get("/api/conversations")
    assert list_response.status_code == 200
    assert len(list_response.json()["conversations"]) == 1
    assert "messages" not in list_response.json()["conversations"][0]
    persisted = client.get(f"/api/conversations/{conversation_id}").json()
    assert persisted == conversation
    assert persisted["messages"][1]["content"] == (
        "The website describes its services. [S1]"
    )
    assert Path(tmp_path, f"{conversation_id}.json").is_file()

    delete_response = client.delete(f"/api/conversations/{conversation_id}")
    assert delete_response.status_code == 200
    assert delete_response.json() == {
        "conversation_id": conversation_id,
        "deleted": True,
    }
    assert client.get(f"/api/conversations/{conversation_id}").status_code == 404
    assert list(client.get("/api/conversations").json()["conversations"]) == []


def test_conversation_requires_completed_processing_and_ready_index(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("WEBMIND_CONVERSATIONS_DIR", str(tmp_path))
    install_ready_job(monkeypatch)
    monkeypatch.setattr(
        api_routes,
        "load_processing_metadata",
        lambda _job_id: {"processing_status": "processing"},
    )
    processing_response = client.post(
        "/api/conversations",
        json={"job_id": JOB_ID},
    )
    assert processing_response.status_code == 409

    install_ready_job(monkeypatch)
    monkeypatch.setattr(
        api_routes,
        "get_vector_index_status",
        lambda _job_id: {"index_status": "not_created"},
    )
    index_response = client.post("/api/conversations", json={"job_id": JOB_ID})
    assert index_response.status_code == 409


def test_conversation_message_persists_user_message_when_model_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("WEBMIND_CONVERSATIONS_DIR", str(tmp_path))
    install_ready_job(monkeypatch)
    created = client.post("/api/conversations", json={"job_id": JOB_ID}).json()

    def unavailable(_job_id: str, _question: str) -> dict:
        raise LLMConnectionError("Local model is unavailable.")

    monkeypatch.setattr(api_routes, "answer_question", unavailable)
    response = client.post(
        f"/api/conversations/{created['conversation_id']}/messages",
        json={"message": "A supported question"},
    )

    assert response.status_code == 503
    stored = client.get(f"/api/conversations/{created['conversation_id']}").json()
    assert [message["role"] for message in stored["messages"]] == ["user"]
    assert stored["messages"][0]["content"] == "A supported question"


def test_insufficient_context_answer_is_saved_without_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("WEBMIND_CONVERSATIONS_DIR", str(tmp_path))
    install_ready_job(monkeypatch)
    created = client.post("/api/conversations", json={"job_id": JOB_ID}).json()
    monkeypatch.setattr(
        api_routes,
        "answer_question",
        lambda _job_id, _question: {
            "answer": "I couldn't find this information on the website.",
            "answer_status": "insufficient_context",
            "sources": [],
            "model": "local-test-model",
            "retrieved_passages": 0,
        },
    )

    response = client.post(
        f"/api/conversations/{created['conversation_id']}/messages",
        json={"message": "What is the population of Tokyo?"},
    )

    assert response.status_code == 200
    assistant_message = response.json()["conversation"]["messages"][1]
    assert assistant_message["answer_status"] == "insufficient_context"
    assert assistant_message["sources"] == []


def test_conversation_endpoints_reject_invalid_ids_and_blank_messages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("WEBMIND_CONVERSATIONS_DIR", str(tmp_path))

    invalid_job = client.post("/api/conversations", json={"job_id": "not-a-uuid"})
    assert invalid_job.status_code == 404
    assert client.get("/api/conversations/not-a-uuid").status_code == 404
    assert client.delete("/api/conversations/not-a-uuid").status_code == 404

    install_ready_job(monkeypatch)
    created = client.post("/api/conversations", json={"job_id": JOB_ID}).json()
    blank_message = client.post(
        f"/api/conversations/{created['conversation_id']}/messages",
        json={"message": "   "},
    )
    assert blank_message.status_code == 422
    assert client.get(f"/api/conversations/{created['conversation_id']}").json()[
        "messages"
    ] == []


def test_corrupt_conversation_storage_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("WEBMIND_CONVERSATIONS_DIR", str(tmp_path))
    (tmp_path / f"{JOB_ID}.json").write_text(
        json.dumps({"conversation_id": JOB_ID, "messages": []}),
        encoding="utf-8",
    )

    response = client.get("/api/conversations")

    assert response.status_code == 500
    assert response.json()["detail"] == "Conversation data is malformed."
