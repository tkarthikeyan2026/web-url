const processingLabels = {
  queued: "Queued",
  processing: "Processing",
  completed: "Complete",
  completed_with_errors: "Complete with warnings",
  failed: "Failed",
};

const indexLabels = {
  ready: "Ready",
  corrupted: "Corrupted — rebuild required",
};

function processingErrorText(error) {
  return typeof error === "string" ? error : error?.error;
}

export default function ProcessingPanel({
  crawlStatus,
  processingStatus,
  isStarting,
  error,
  onStart,
  indexStatus,
  isCreatingIndex,
  indexError,
  onCreateIndex,
  retrievalAvailability,
  retrievalQuestion,
  onRetrievalQuestionChange,
  retrievalResponse,
  isRetrieving,
  retrievalError,
  onRetrieve,
  llmStatus,
  answerResponse,
  isGeneratingAnswer,
  answerError,
  onGenerateAnswer,
  onStartChat,
  isCreatingChat,
}) {
  const crawlFinished = [
    "completed",
    "completed_with_errors",
  ].includes(crawlStatus?.status);
  const canStart = crawlFinished && crawlStatus.pages_processed > 0;
  const isActive = ["queued", "processing"].includes(
    processingStatus?.processing_status,
  );
  const isComplete = [
    "completed",
    "completed_with_errors",
  ].includes(processingStatus?.processing_status);
  const isFailed = processingStatus?.processing_status === "failed";
  const canCreateIndex = isComplete && processingStatus.total_chunks > 0;
  const indexReady = indexStatus?.index_status === "ready";
  const indexCorrupted = indexStatus?.index_status === "corrupted";
  const errors = processingStatus?.processing_errors ?? [];

  if (!canStart) return null;

  return (
    <section className="processing-card" aria-labelledby="processing-heading">
      <div className="section-heading compact-heading">
        <div>
          <p className="eyebrow">Phase 3</p>
          <h2 id="processing-heading">Text processing &amp; embeddings</h2>
        </div>
        {processingStatus && (
          <span
            className={`processing-status-pill ${isFailed ? "is-failed" : isComplete ? "is-complete" : ""}`}
          >
            {processingLabels[processingStatus.processing_status] ?? "Not started"}
          </span>
        )}
      </div>

      <p className="processing-description">
        Create overlapping, sentence-aware chunks and CPU embeddings using the
        open-source MiniLM model.
      </p>

      <button
        className="process-content-button"
        type="button"
        onClick={onStart}
        disabled={isStarting || isActive || isComplete}
      >
        {isStarting ? (
          <>
            <span className="button-spinner" />
            Starting processing
          </>
        ) : isActive ? (
          <>
            <span className="button-spinner" />
            Processing website content
          </>
        ) : isComplete ? (
          "Content processed"
        ) : isFailed ? (
          "Retry processing"
        ) : (
          "Process Website Content"
        )}
      </button>

      {processingStatus && (
        <div className="processing-stats">
          <div className="processing-stat">
            <span>Pages processed</span>
            <strong>
              {processingStatus.processed_pages} / {processingStatus.total_pages}
            </strong>
          </div>
          <div className="processing-stat">
            <span>Chunks generated</span>
            <strong>{processingStatus.total_chunks}</strong>
          </div>
          <div className="processing-stat">
            <span>Embedding dimension</span>
            <strong>{processingStatus.embedding_dimension || "—"}</strong>
          </div>
          <div className="processing-stat model-stat">
            <span>Model</span>
            <strong>{processingStatus.model_name}</strong>
          </div>
        </div>
      )}

      {isComplete && !errors.length && (
        <p className="processing-success" role="status">
          Website content has been processed and saved for semantic search.
        </p>
      )}
      {isComplete && errors.length > 0 && (
        <p className="processing-warning" role="status">
          Processing finished with {errors.length} warning
          {errors.length === 1 ? "" : "s"}.
        </p>
      )}
      {isFailed && (
        <p className="processing-failure" role="alert">
          {errors.map(processingErrorText).filter(Boolean).join(" ")}
        </p>
      )}
      {error && <p className="processing-failure" role="alert">{error}</p>}

      {canCreateIndex && (
        <div className="index-section">
          <div className="section-heading compact-heading">
            <div>
              <p className="eyebrow">Phase 4</p>
              <h3>Semantic search index</h3>
            </div>
            {isCreatingIndex ? (
              <span className="processing-status-pill">Creating</span>
            ) : indexStatus ? (
              <span
                className={`processing-status-pill ${indexReady ? "is-complete" : indexCorrupted ? "is-failed" : ""}`}
              >
                {indexLabels[indexStatus.index_status] ?? "Not created"}
              </span>
            ) : null}
          </div>

          <p className="processing-description">
            Build a private FAISS cosine-similarity index for this website.
          </p>
          <button
            className="process-content-button"
            type="button"
            onClick={onCreateIndex}
            disabled={isCreatingIndex || indexReady}
          >
            {isCreatingIndex
              ? "Creating search index"
              : indexReady
                ? "Search index ready"
                : "Create Search Index"}
          </button>

          {indexStatus && (
            <div className="processing-stats">
              <div className="processing-stat">
                <span>Vectors stored</span>
                <strong>{indexStatus.total_vectors}</strong>
              </div>
              <div className="processing-stat">
                <span>Embedding dimension</span>
                <strong>{indexStatus.embedding_dimension || "—"}</strong>
              </div>
              <div className="processing-stat model-stat">
                <span>Embedding model</span>
                <strong>{indexStatus.embedding_model}</strong>
              </div>
              {indexStatus.created_at && (
                <div className="processing-stat">
                  <span>Created</span>
                  <strong>{new Date(indexStatus.created_at).toLocaleString()}</strong>
                </div>
              )}
            </div>
          )}

          {indexReady && (
            <p className="processing-success" role="status">
              Search index created successfully.
            </p>
          )}
          {indexError && <p className="processing-failure" role="alert">{indexError}</p>}

          {indexReady && (
            <button
              className="process-content-button start-chat-button"
              type="button"
              onClick={onStartChat}
              disabled={isCreatingChat}
            >
              {isCreatingChat ? "Starting conversation..." : "Start website conversation"}
            </button>
          )}

          {indexReady && (
            <div className="retrieval-section">
              <div className="retrieval-status" role="status">
                {retrievalAvailability?.index_available
                  ? `Retrieval ready · minimum similarity ${retrievalAvailability.retrieval_configuration.minimum_similarity.toFixed(2)}`
                  : "Search index is ready for retrieval"}
              </div>
              <h3>Retrieve website information</h3>
              <p className="eyebrow retrieval-eyebrow">Phase 5 · grounded passages</p>
              <div
                className={`llm-status ${llmStatus?.available ? "is-available" : "is-unavailable"}`}
                role="status"
              >
                {llmStatus?.available
                  ? `Answer generation ready · ${llmStatus.provider} / ${llmStatus.model_name}`
                  : llmStatus
                    ? `Answer generation unavailable · ${llmStatus.error || "LLM provider is not available."}`
                    : "Checking local LLM availability"}
              </div>
              <form className="semantic-search-form" onSubmit={onRetrieve}>
                <label htmlFor="website-question">Question</label>
                <textarea
                  id="website-question"
                  value={retrievalQuestion}
                  onChange={(event) => onRetrievalQuestionChange(event.target.value)}
                  placeholder="What information does this website provide?"
                  maxLength={2000}
                  required
                />
                <button
                  className="process-content-button"
                  type="submit"
                  disabled={isRetrieving || !retrievalQuestion.trim()}
                >
                  {isRetrieving ? "Retrieving information" : "Retrieve Information"}
                </button>
              </form>
              <button
                className="process-content-button answer-button"
                type="button"
                onClick={onGenerateAnswer}
                disabled={isGeneratingAnswer || !retrievalQuestion.trim()}
              >
                {isGeneratingAnswer ? "Generating grounded answer" : "Generate Answer"}
              </button>

              {retrievalError && (
                <p className="processing-failure" role="alert">{retrievalError}</p>
              )}
              {answerError && (
                <p className="processing-failure" role="alert">
                  Answer generation failed: {answerError}
                </p>
              )}
              {answerResponse && (
                <section className="answer-response" aria-live="polite">
                  <p
                    className={`retrieval-result-status ${answerResponse.answer_status === "answered" ? "is-sufficient" : "is-insufficient"}`}
                    role="status"
                  >
                    {answerResponse.answer_status === "answered"
                      ? `Answer generated · ${answerResponse.model}`
                      : "Insufficient website context"}
                  </p>
                  <p className="answer-text">{answerResponse.answer}</p>
                  {answerResponse.sources.length > 0 && (
                    <div className="answer-sources">
                      <strong>Sources</strong>
                      {answerResponse.sources.map((source) => (
                        <a
                          key={source.page_url}
                          href={source.page_url}
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          {source.page_title || source.page_url}
                        </a>
                      ))}
                    </div>
                  )}
                </section>
              )}
              {retrievalResponse && (
                <div className="retrieval-response" aria-live="polite">
                  <p
                    className={`retrieval-result-status ${retrievalResponse.insufficient_context ? "is-insufficient" : "is-sufficient"}`}
                    role="status"
                  >
                    {retrievalResponse.insufficient_context
                      ? "Insufficient website context"
                      : "Relevant website passages retrieved"}
                  </p>
                  {retrievalResponse.insufficient_context && (
                    <p className="processing-warning">
                      No passages met the configured relevance threshold and context limit.
                      No answer has been generated.
                    </p>
                  )}
                  {retrievalResponse.retrieved_passages.length > 0 && (
                    <div className="search-results">
                      <p className="search-result-count">
                        {retrievalResponse.retrieved_passage_count} retrieved passage
                        {retrievalResponse.retrieved_passage_count === 1 ? "" : "s"}
                      </p>
                      {retrievalResponse.retrieved_passages.map((result) => (
                        <article className="search-result" key={result.chunk_id}>
                          <div className="search-result-heading">
                            <a
                              href={result.page_url}
                              target="_blank"
                              rel="noopener noreferrer"
                            >
                              {result.page_title || result.page_url}
                            </a>
                            <span>Score {result.similarity_score.toFixed(3)}</span>
                          </div>
                          <p>{result.chunk_text}</p>
                          <a
                            className="search-result-url"
                            href={result.page_url}
                            target="_blank"
                            rel="noopener noreferrer"
                          >
                            {result.page_url}
                          </a>
                        </article>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
