function conversationLabel(conversation) {
  return conversation.conversation_title === "New conversation"
    ? conversation.website_title
    : conversation.conversation_title;
}

export default function ConversationHistory({
  conversations,
  activeConversationId,
  isLoading,
  error,
  isCreating,
  onOpen,
  onDelete,
  onNew,
}) {
  return (
    <section className="history-card" aria-labelledby="history-heading">
      <div className="section-heading compact-heading">
        <div>
          <p className="eyebrow">Your activity</p>
          <h2 id="history-heading">Conversation history</h2>
        </div>
        <div className="history-actions">
          <span className="history-count">{conversations.length}</span>
          <button
            className="history-new"
            type="button"
            onClick={onNew}
            disabled={!conversations.length || isCreating}
          >
            {isCreating ? "Starting..." : "New chat"}
          </button>
        </div>
      </div>
      {error && <p className="processing-failure" role="alert">{error}</p>}
      {isLoading ? (
        <p className="history-message" role="status">Loading conversations…</p>
      ) : conversations.length ? (
        <ul className="history-list">
          {conversations.map((conversation) => (
            <li className="history-list-item" key={conversation.conversation_id}>
              <button
                className={`history-open ${activeConversationId === conversation.conversation_id ? "is-active" : ""}`}
                type="button"
                onClick={() => onOpen(conversation.conversation_id)}
              >
                <strong>{conversationLabel(conversation)}</strong>
                <span>{conversation.website_title}</span>
              </button>
              <button
                className="history-delete"
                type="button"
                aria-label={`Delete ${conversationLabel(conversation)}`}
                onClick={() => onDelete(conversation.conversation_id)}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <div className="empty-history">
          <div className="history-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none">
              <path
                d="M5 5.8A2.8 2.8 0 0 1 7.8 3h8.4A2.8 2.8 0 0 1 19 5.8v7.4a2.8 2.8 0 0 1-2.8 2.8h-4.7L7 20v-4.1a2.8 2.8 0 0 1-2-2.7V5.8Z"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinejoin="round"
              />
              <path d="M8.5 8h7M8.5 11h4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
          </div>
          <h3>No conversations yet</h3>
          <p>Start a chat from a website after its search index is ready.</p>
        </div>
      )}
    </section>
  );
}
