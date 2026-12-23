const statusLabels = {
  queued: "Queued",
  running: "Crawling",
  completed: "Complete",
  completed_with_errors: "Partial",
  failed: "Failed",
};

function StatusIndicator({ label, status, message }) {
  const isReady = status === "ready" || status === "completed";
  const isFailed = status === "failed";
  return (
    <div className="status-row">
      <span
        className={`status-dot ${isReady ? "is-ready" : ""} ${isFailed ? "is-failed" : ""}`}
      />
      <div className="status-copy">
        <span className="status-label">{label}</span>
        <span className="status-message">{message}</span>
      </div>
      <span
        className={`status-tag ${isReady ? "tag-ready" : ""} ${isFailed ? "tag-failed" : "tag-pending"}`}
      >
        {statusLabels[status] ?? (isReady ? "Connected" : "Waiting")}
      </span>
    </div>
  );
}

export default function StatusPanel({
  backendConnected,
  crawlStatus,
  crawlError,
}) {
  const currentStatus = crawlStatus?.status;
  const isCrawling = currentStatus === "queued" || currentStatus === "running";
  const progress = crawlStatus?.progress ?? 0;
  const failedCount = crawlStatus?.failed_pages?.length ?? 0;

  return (
    <section className="status-panel" aria-labelledby="status-heading">
      <div className="section-heading compact-heading">
        <div>
          <p className="eyebrow">Workspace</p>
          <h2 id="status-heading">Analysis status</h2>
        </div>
        <span className="phase-label">PHASE 6</span>
      </div>
      <StatusIndicator
        label="Backend"
        status={backendConnected ? "ready" : "pending"}
        message={
          backendConnected
            ? "API is responding"
            : "Waiting for API connection"
        }
      />
      <StatusIndicator
        label="Website crawl"
        status={currentStatus ?? "pending"}
        message={
          crawlStatus
            ? crawlStatus.current_url
              ? `Crawling ${crawlStatus.current_url}`
              : `${crawlStatus.pages_processed} of ${crawlStatus.pages_discovered} pages processed`
            : "Submit a public website URL to begin"
        }
      />
      {crawlStatus && (
        <div className="crawl-progress">
          <div className="progress-caption">
            <span>Progress</span>
            <span>{Math.round(progress)}%</span>
          </div>
          <div
            className="progress-track"
            role="progressbar"
            aria-label="Website crawl progress"
            aria-valuemin="0"
            aria-valuemax="100"
            aria-valuenow={Math.round(progress)}
          >
            <span style={{ width: `${progress}%` }} />
          </div>
          <div className="crawl-counts">
            <span><strong>{crawlStatus.pages_discovered}</strong> discovered</span>
            <span><strong>{crawlStatus.pages_processed}</strong> processed</span>
            <span className={failedCount ? "failed-count" : ""}>
              <strong>{failedCount}</strong> failed
            </span>
          </div>
        </div>
      )}
      {isCrawling && (
        <p className="crawl-current-note" role="status">
          Crawl is running in the background. This panel refreshes automatically.
        </p>
      )}
      {crawlStatus?.error && (
        <p className="crawl-error" role="alert">{crawlStatus.error}</p>
      )}
      {crawlError && <p className="crawl-error" role="alert">{crawlError}</p>}
    </section>
  );
}
