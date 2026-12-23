from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import AnyHttpUrl, BaseModel, Field, field_validator

from app.services.crawler import run_crawl_job
from app.services.content_processing import (
    queue_content_processing,
    run_content_processing_job,
)
from app.services.embeddings import EmbeddingModelError, MODEL_NAME
from app.services.processing_storage import load_chunks, load_processing_metadata
from app.services.storage import load_job, normalize_identifier, save_job
from app.services.url_utils import (
    WebsiteURLValidationError,
    normalize_website_url,
    validate_public_destination,
)
from app.services.vector_index import (
    IndexCorruptError,
    IndexInputError,
    IndexNotCreatedError,
    VectorIndexError,
    create_vector_index,
    get_vector_index_status,
    search_vector_index,
)
from app.services.query_processing import MAX_QUESTION_LENGTH, QueryValidationError
from app.services.retrieval import (
    RetrievalConfigurationError,
    retrieve_information,
    retrieval_status,
)
from app.services.answer_generation import answer_question
from app.services.conversation_storage import (
    ConversationNotFoundError,
    ConversationStorageError,
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
    update_conversation,
)
from app.services.llm.base import LLMError
from app.services.llm.llm_factory import get_llm_status

router = APIRouter()


class AnalyzeRequest(BaseModel):
    url: AnyHttpUrl

    @field_validator("url")
    @classmethod
    def reject_credentials(cls, value: AnyHttpUrl) -> AnyHttpUrl:
        try:
            normalize_website_url(str(value))
        except WebsiteURLValidationError as exc:
            raise ValueError(str(exc)) from exc
        return value


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be empty.")
        return value


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be empty.")
        return value


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be empty.")
        return value


class ConversationCreateRequest(BaseModel):
    job_id: str = Field(min_length=1, max_length=64)


class ConversationMessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must not be empty.")
        return value.strip()


class AnswerSource(BaseModel):
    page_title: str
    page_url: str


class AnswerResponse(BaseModel):
    job_id: str
    question: str
    answer: str
    answer_status: Literal["answered", "insufficient_context"]
    sources: list[AnswerSource]
    retrieved_passages: int = Field(ge=0)
    model: str


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/api/status")
def application_status() -> dict[str, str | int]:
    return {"status": "running", "application": "WebMind AI", "phase": 7}


@router.post("/api/analyze", status_code=status.HTTP_202_ACCEPTED)
def analyze_website(
    request: AnalyzeRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, str]:
    website_url = normalize_website_url(str(request.url))
    try:
        website_url = validate_public_destination(website_url)
    except WebsiteURLValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    job_id = uuid4().hex
    now = datetime.now(timezone.utc).isoformat()
    save_job(
        {
            "job_id": job_id,
            "website_url": website_url,
            "status": "queued",
            "created_at": now,
            "updated_at": now,
            "pages_discovered": 1,
            "pages_processed": 0,
            "failed_pages": [],
            "pages": [],
            "current_url": None,
            "progress": 0.0,
        }
    )
    background_tasks.add_task(run_crawl_job, job_id, website_url)
    return {"job_id": job_id, "status": "queued", "url": website_url}


def _load_existing_job(job_id: str) -> dict[str, Any]:
    if normalize_identifier(job_id) is None:
        raise HTTPException(status_code=404, detail="Crawl job not found.")
    job = load_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Crawl job not found.")
    return job


@router.get("/api/status/{job_id}")
def crawl_status(job_id: str) -> dict[str, Any]:
    job = _load_existing_job(job_id)
    return {
        "job_id": job["job_id"],
        "website_url": job["website_url"],
        "status": job["status"],
        "pages_discovered": job["pages_discovered"],
        "pages_processed": job["pages_processed"],
        "failed_pages": job["failed_pages"],
        "current_url": job["current_url"],
        "progress": job["progress"],
        "error": job.get("error"),
    }


@router.get("/api/pages/{job_id}")
def crawl_pages(job_id: str) -> dict[str, Any]:
    job = _load_existing_job(job_id)
    pages = [
        {
            "page_id": page["page_id"],
            "url": page["url"],
            "title": page["title"],
            "extracted_at": page["extracted_at"],
            "status": page["status"],
        }
        for page in job["pages"]
    ]
    return {"job_id": job["job_id"], "pages": pages}


@router.get("/api/pages/{job_id}/{page_id}")
def crawl_page_content(job_id: str, page_id: str) -> dict[str, Any]:
    job = _load_existing_job(job_id)
    normalized_page_id = normalize_identifier(page_id)
    page = next(
        (
            page
            for page in job["pages"]
            if normalize_identifier(page["page_id"]) == normalized_page_id
        ),
        None,
    )
    if normalized_page_id is None or page is None:
        raise HTTPException(status_code=404, detail="Extracted page not found.")
    return {"job_id": job["job_id"], **page}


def _load_processing_crawl_job(job_id: str) -> dict[str, Any]:
    if normalize_identifier(job_id) is None:
        raise HTTPException(status_code=404, detail="Crawl job not found.")
    crawl_job = load_job(job_id)
    if crawl_job is None:
        raise HTTPException(status_code=404, detail="Crawl job not found.")
    return crawl_job


def _processing_status_payload(
    job_id: str,
    crawl_job: dict[str, Any],
) -> dict[str, Any]:
    pages = crawl_job.get("pages", [])
    metadata = load_processing_metadata(job_id)
    if metadata is None:
        metadata = {
            "job_id": job_id,
            "processing_status": "not_started",
            "total_pages": len(pages) if isinstance(pages, list) else 0,
            "processed_pages": 0,
            "total_chunks": 0,
            "embedding_dimension": 0,
            "model_name": MODEL_NAME,
            "processing_errors": [],
        }
    return {
        "job_id": metadata["job_id"],
        "processing_status": metadata["processing_status"],
        "total_pages": metadata["total_pages"],
        "processed_pages": metadata.get("processed_pages", 0),
        "total_chunks": metadata["total_chunks"],
        "embedding_dimension": metadata["embedding_dimension"],
        "model_name": metadata["model_name"],
        "processing_errors": metadata["processing_errors"],
    }


@router.post("/api/process/{job_id}")
def process_website_content(
    job_id: str,
    background_tasks: BackgroundTasks,
) -> JSONResponse:
    crawl_job = _load_processing_crawl_job(job_id)
    if crawl_job.get("status") not in {"completed", "completed_with_errors"}:
        raise HTTPException(
            status_code=409,
            detail="Website crawling must finish before content can be processed.",
        )
    if not isinstance(crawl_job.get("pages"), list):
        raise HTTPException(status_code=409, detail="Crawl job contains no page data.")

    try:
        metadata, should_schedule = queue_content_processing(job_id, crawl_job)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Crawl job not found.") from exc
    if should_schedule:
        background_tasks.add_task(run_content_processing_job, job_id)

    response_status = (
        status.HTTP_202_ACCEPTED
        if should_schedule or metadata["processing_status"] in {"queued", "processing"}
        else status.HTTP_200_OK
    )
    payload = _processing_status_payload(job_id, crawl_job)
    if should_schedule:
        payload.update(
            {
                "processing_status": "queued",
                "processed_pages": 0,
                "total_chunks": 0,
                "embedding_dimension": 0,
                "processing_errors": [],
            }
        )
    return JSONResponse(status_code=response_status, content=payload)


@router.get("/api/process/status/{job_id}")
def content_processing_status(job_id: str) -> dict[str, Any]:
    crawl_job = _load_processing_crawl_job(job_id)
    return _processing_status_payload(job_id, crawl_job)


@router.get("/api/process/chunks/{job_id}")
def processed_chunks(job_id: str) -> dict[str, Any]:
    crawl_job = _load_processing_crawl_job(job_id)
    metadata = load_processing_metadata(job_id)
    chunks = load_chunks(job_id) or []
    return {
        "job_id": crawl_job["job_id"],
        "processing_status": (
            metadata["processing_status"] if metadata else "not_started"
        ),
        "chunks": chunks,
    }


@router.post("/api/index/{job_id}")
def create_website_index(job_id: str) -> dict[str, Any]:
    _load_existing_job(job_id)
    try:
        return create_vector_index(job_id)
    except IndexInputError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Crawl job not found.") from exc
    except VectorIndexError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/index/status/{job_id}")
def website_index_status(job_id: str) -> dict[str, Any]:
    _load_existing_job(job_id)
    try:
        return get_vector_index_status(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Crawl job not found.") from exc


@router.post("/api/search/{job_id}")
def search_website(job_id: str, request: SearchRequest) -> dict[str, Any]:
    _load_existing_job(job_id)
    try:
        results = search_vector_index(
            job_id,
            request.question,
            top_k=request.top_k,
        )
    except IndexNotCreatedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except IndexCorruptError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except EmbeddingModelError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except VectorIndexError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "question": request.question,
        "num_results": len(results),
        "results": results,
    }


@router.post("/api/retrieve/{job_id}")
def retrieve_website_information(
    job_id: str,
    request: RetrieveRequest,
) -> dict[str, Any]:
    _load_existing_job(job_id)
    try:
        return retrieve_information(
            job_id,
            request.question,
            top_k=request.top_k,
        )
    except IndexNotCreatedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except IndexCorruptError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except EmbeddingModelError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except QueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RetrievalConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/retrieve/status/{job_id}")
def website_retrieval_status(job_id: str) -> dict[str, Any]:
    _load_existing_job(job_id)
    try:
        return retrieval_status(job_id)
    except RetrievalConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Crawl job not found.") from exc


@router.get("/api/llm/status")
def llm_status() -> dict[str, str | bool | None]:
    return get_llm_status()


@router.post("/api/answer/{job_id}", response_model=AnswerResponse)
def generate_website_answer(
    job_id: str,
    request: AnswerRequest,
) -> dict[str, Any]:
    _load_existing_job(job_id)
    try:
        return answer_question(job_id, request.question)
    except IndexNotCreatedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except IndexCorruptError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except EmbeddingModelError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except QueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RetrievalConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/api/conversations", status_code=status.HTTP_201_CREATED)
def start_conversation(request: ConversationCreateRequest) -> dict[str, Any]:
    crawl_job = _load_existing_job(request.job_id)
    if crawl_job.get("status") not in {"completed", "completed_with_errors"}:
        raise HTTPException(
            status_code=409,
            detail="Website crawling must finish before starting a conversation.",
        )

    try:
        processing_metadata = load_processing_metadata(request.job_id)
        if (
            not isinstance(processing_metadata, dict)
            or processing_metadata.get("processing_status")
            not in {"completed", "completed_with_errors"}
        ):
            raise HTTPException(
                status_code=409,
                detail="Website content processing must finish before starting a conversation.",
            )
        index_status = get_vector_index_status(request.job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Crawl job not found.") from exc
    if index_status.get("index_status") != "ready":
        raise HTTPException(
            status_code=409,
            detail="A ready search index is required before starting a conversation.",
        )

    pages = crawl_job.get("pages")
    page_title = next(
        (
            page.get("title")
            for page in pages
            if isinstance(page, dict) and isinstance(page.get("title"), str) and page["title"].strip()
        ),
        "",
    ) if isinstance(pages, list) else ""
    website_url = crawl_job.get("website_url", "")
    website_title = page_title or urlsplit(website_url).netloc or website_url
    try:
        return create_conversation(
            job_id=request.job_id,
            website_url=website_url,
            website_title=website_title,
        )
    except (ValueError, ConversationStorageError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/conversations")
def conversations() -> dict[str, Any]:
    try:
        return {"conversations": list_conversations()}
    except ConversationStorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _load_conversation_or_404(conversation_id: str) -> dict[str, Any]:
    try:
        return get_conversation(conversation_id)
    except (ValueError, ConversationNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    except ConversationStorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/conversations/{conversation_id}")
def conversation_detail(conversation_id: str) -> dict[str, Any]:
    return _load_conversation_or_404(conversation_id)


@router.post("/api/conversations/{conversation_id}/messages")
def send_conversation_message(
    conversation_id: str,
    request: ConversationMessageRequest,
) -> dict[str, Any]:
    conversation = _load_conversation_or_404(conversation_id)
    now = datetime.now(timezone.utc).isoformat()
    user_message = {
        "message_id": uuid4().hex,
        "role": "user",
        "content": request.message,
        "created_at": now,
    }

    def append_user_message(current: dict[str, Any]) -> None:
        if current["conversation_id"] != conversation["conversation_id"]:
            raise ConversationStorageError("Conversation identity changed unexpectedly.")
        current["messages"].append(user_message)
        current["updated_at"] = now
        if current.get("conversation_title") == "New conversation":
            title = request.message.strip()
            current["conversation_title"] = (
                title if len(title) <= 56 else f"{title[:53].rstrip()}..."
            )

    try:
        conversation = update_conversation(conversation_id, append_user_message)
    except (ValueError, ConversationNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    except ConversationStorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    try:
        answer = answer_question(conversation["job_id"], request.message)
    except IndexNotCreatedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except IndexCorruptError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except EmbeddingModelError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except QueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RetrievalConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    assistant_message = {
        "message_id": uuid4().hex,
        "role": "assistant",
        "content": answer["answer"],
        "answer_status": answer["answer_status"],
        "sources": answer["sources"],
        "model": answer["model"],
        "retrieved_passages": answer["retrieved_passages"],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    def append_assistant_message(current: dict[str, Any]) -> None:
        current["messages"].append(assistant_message)
        current["updated_at"] = assistant_message["created_at"]

    try:
        updated_conversation = update_conversation(
            conversation_id,
            append_assistant_message,
        )
    except (ValueError, ConversationNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    except ConversationStorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"conversation": updated_conversation}


@router.delete("/api/conversations/{conversation_id}")
def remove_conversation(conversation_id: str) -> dict[str, Any]:
    try:
        delete_conversation(conversation_id)
    except (ValueError, ConversationNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    except ConversationStorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"conversation_id": normalize_identifier(conversation_id), "deleted": True}
