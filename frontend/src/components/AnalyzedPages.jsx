export default function AnalyzedPages({ pages, crawlStatus }) {
  const hasCompleted = [
    "completed",
    "completed_with_errors",
    "failed",
  ].includes(crawlStatus?.status);

  return (
    <section className="analyzed-pages-card" aria-labelledby="pages-heading">
      <div className="section-heading compact-heading">
        <div>
          <p className="eyebrow">Website content</p>
          <h2 id="pages-heading">Extracted pages</h2>
        </div>
        <span className="history-count">{pages.length}</span>
      </div>
      {pages.length ? (
        <ul className="analyzed-pages-list">
          {pages.map((page) => (
            <li key={page.page_id}>
              <span className={`page-status-dot ${page.status === "empty" ? "is-empty" : ""}`} />
              <a href={page.url} target="_blank" rel="noreferrer">
                <span className="page-title">{page.title}</span>
                <span className="page-url">{page.url}</span>
              </a>
              {page.status === "empty" && (
                <span className="empty-page-label">No text</span>
              )}
            </li>
          ))}
        </ul>
      ) : (
        <div className="pages-empty-state">
          <p>
            {hasCompleted
              ? "No readable pages were extracted. Check the crawl status for details."
              : "Page titles will appear here as the website is crawled."}
          </p>
        </div>
      )}
    </section>
  );
}
