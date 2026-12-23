function SparkleIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="m12 3 1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7L12 3Z"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
      <path d="m19 16 .8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z" fill="currentColor" />
    </svg>
  );
}

export default function ChatPreview() {
  return (
    <section className="chat-card" aria-labelledby="chat-heading">
      <header className="chat-header">
        <div className="chat-title">
          <span className="chat-avatar">
            <SparkleIcon />
          </span>
          <div>
            <h2 id="chat-heading">Website assistant</h2>
            <span className="chat-subtitle">Your content, ready to explore</span>
          </div>
        </div>
        <span className="preview-pill">PREVIEW</span>
      </header>

      <div className="chat-body">
        <div className="chat-date">A GLIMPSE OF WHAT&apos;S AHEAD</div>
        <div className="assistant-message">
          <span className="message-avatar"><SparkleIcon /></span>
          <div className="message-content">
            <span className="message-author">WebMind</span>
            <div className="message-bubble">
              Ask questions and get grounded answers from the website you
              analyze.
            </div>
          </div>
        </div>
        <div className="sample-question">
          <span aria-hidden="true">↗</span>
          What are the key takeaways from this page?
        </div>
        <div className="preview-notice">
          <span className="notice-icon" aria-hidden="true">i</span>
          <p>
            Chat is a design preview. AI answers are not available yet.
          </p>
        </div>
      </div>

      <form className="chat-composer" onSubmit={(event) => event.preventDefault()}>
        <input
          type="text"
          placeholder="Chat will be available in Phase 2"
          aria-label="Chat message"
          disabled
        />
        <button type="submit" disabled aria-label="Send message">
          <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
            <path
              d="m3 9 13-6-4.8 14-2.6-5.5L3 9Z"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinejoin="round"
            />
            <path d="m8.6 11.5 4-4" stroke="currentColor" strokeWidth="1.5" />
          </svg>
        </button>
      </form>
    </section>
  );
}
