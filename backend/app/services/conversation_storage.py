import json
import logging
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from app.services.storage import normalize_identifier

logger = logging.getLogger(__name__)
_conversation_lock = threading.RLock()


class ConversationNotFoundError(LookupError):
    pass


class ConversationStorageError(RuntimeError):
    pass


def _conversation_directory() -> Path:
    default_directory = Path(__file__).resolve().parents[2] / "data" / "conversations"
    configured_directory = os.getenv("WEBMIND_CONVERSATIONS_DIR")
    return Path(configured_directory).expanduser() if configured_directory else default_directory


def _conversation_path(conversation_id: str) -> Path:
    normalized_id = normalize_identifier(conversation_id)
    if normalized_id is None:
        raise ValueError("Invalid conversation identifier.")
    return _conversation_directory() / f"{normalized_id}.json"


def _read_conversation(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as conversation_file:
            conversation = json.load(conversation_file)
    except FileNotFoundError as exc:
        raise ConversationNotFoundError("Conversation not found.") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.exception("Could not read conversation file %s.", path.name)
        raise ConversationStorageError("Conversation data is unavailable or corrupted.") from exc

    required_strings = (
        "job_id",
        "website_url",
        "website_title",
        "conversation_title",
        "created_at",
        "updated_at",
    )
    if (
        not isinstance(conversation, dict)
        or conversation.get("conversation_id") != path.stem
        or not all(isinstance(conversation.get(key), str) for key in required_strings)
        or not isinstance(conversation.get("messages"), list)
    ):
        raise ConversationStorageError("Conversation data is malformed.")
    for message in conversation["messages"]:
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or message["role"] not in {"user", "assistant"}
            or not isinstance(message.get("message_id"), str)
            or not isinstance(message.get("content"), str)
            or not isinstance(message.get("created_at"), str)
            or (
                message["role"] == "assistant"
                and (
                    not isinstance(message.get("sources"), list)
                    or any(
                        not isinstance(source, dict)
                        or not isinstance(source.get("page_title"), str)
                        or not isinstance(source.get("page_url"), str)
                        for source in message["sources"]
                    )
                )
            )
        ):
            raise ConversationStorageError("Conversation message data is malformed.")
    return conversation


def _write_conversation(path: Path, conversation: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
            json.dump(conversation, temporary_file, ensure_ascii=False, indent=2)
        os.replace(temporary_path, path)
    except OSError as exc:
        logger.exception("Could not save conversation %s.", path.stem)
        raise ConversationStorageError("Conversation could not be saved.") from exc
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def create_conversation(
    *,
    job_id: str,
    website_url: str,
    website_title: str,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    conversation_id = uuid4().hex
    conversation = {
        "conversation_id": conversation_id,
        "job_id": normalize_identifier(job_id),
        "website_url": website_url,
        "website_title": website_title,
        "conversation_title": "New conversation",
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    with _conversation_lock:
        _write_conversation(_conversation_path(conversation_id), conversation)
    return conversation


def get_conversation(conversation_id: str) -> dict[str, Any]:
    path = _conversation_path(conversation_id)
    with _conversation_lock:
        return _read_conversation(path)


def update_conversation(
    conversation_id: str,
    update: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    path = _conversation_path(conversation_id)
    with _conversation_lock:
        conversation = _read_conversation(path)
        update(conversation)
        _write_conversation(path, conversation)
        return conversation


def list_conversations() -> list[dict[str, Any]]:
    directory = _conversation_directory()
    if not directory.exists():
        return []

    with _conversation_lock:
        conversations = [
            _read_conversation(path)
            for path in directory.glob("*.json")
            if normalize_identifier(path.stem) is not None
        ]
    conversations.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return [
        {
            key: conversation[key]
            for key in (
                "conversation_id",
                "job_id",
                "website_url",
                "website_title",
                "conversation_title",
                "created_at",
                "updated_at",
            )
        }
        for conversation in conversations
    ]


def delete_conversation(conversation_id: str) -> None:
    path = _conversation_path(conversation_id)
    with _conversation_lock:
        try:
            path.unlink()
        except FileNotFoundError as exc:
            raise ConversationNotFoundError("Conversation not found.") from exc
        except OSError as exc:
            logger.exception("Could not delete conversation %s.", path.stem)
            raise ConversationStorageError("Conversation could not be deleted.") from exc
