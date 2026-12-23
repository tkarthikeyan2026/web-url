function ChatMark() {
  return (
    <span className="chat-workspace-mark" aria-hidden="true">W</span>
  );
}

function ConversationItem({ conversation, active, isBusy, onOpen, onDelete }) {
  const label = conversation.conversation_title === "New conversation"
    ? conversation.website_title
    : conversation.conversation_title;

  return (
    <li className={`chat-history-item ${active ? "is-active" : ""}`}>
      <button
        className="chat-history-open"
        type="button"
        onClick={() => onOpen(conversation.conversation_id)}
        disabled={isBusy}
      >
        <strong>{label}</strong>
        <span>{conversation.website_title}</span>
      </button>
      <button
        className="chat-history-delete"
        type="button"
        aria-label={`Delete ${label}`}
        onClick={() => onDelete(conversation.conversation_id)}
        disabled={isBusy}
      >
        ×
      </button>
    </li>
  );
}

function Message({ message }) {
  const isAssistant = message.role === "assistant";
  return (
    <article className={`chat-message ${isAssistant ? "assistant" : "visitor"}`}>
      <div className="chat-message-label">{isAssistant ? "WebMind AI" : "You"}</div>
      <p className="chat-message-content">{message.content}</p>
      {isAssistant && message.answer_status === "insufficient_context" && (
        <p className="chat-insufficient-note" role="status">
          The website content did not provide enough information to answer this.
        </p>
      )}
      {isAssistant && message.sources?.length > 0 && (
        <div className="chat-message-sources">
          <strong>Sources</strong>
          {message.sources.map((source, index) => (
            <a
              key={source.page_url}
              href={source.page_url}
              target="_blank"
              rel="noopener noreferrer"
            >
              <span>[S{index + 1}] {source.page_title || source.page_url}</span>
              <small>{source.page_url}</small>
            </a>
          ))}
        </div>
      )}
    </article>
  );
}

export default function ChatWorkspace({
  conversations,
  activeConversation,
  chatJobId,
  websiteTitle,
  websiteUrl,
  isLoadingConversation,
  isLoadingConversations,
  conversationError,
  llmStatus,
  messageDraft,
  isSending,
  isCreatingConversation,
  canStartConversation,
  onNewConversation,
  onOpenConversation,
  onDeleteConversation,
  onBackToDashboard,
  onMessageDraftChange,
  onSendMessage,
}) {
  const messages = activeConversation?.messages ?? [];
  const canSendMessage = Boolean(activeConversation?.job_id ?? chatJobId);
  const displayedWebsiteTitle =
    activeConversation?.website_title ?? websiteTitle ?? "Website conversation";
  const displayedWebsiteUrl = activeConversation?.website_url ?? websiteUrl;

  return (
    <section className="chat-workspace" aria-label="Website conversations">
      <aside className="chat-sidebar">
        <div className="chat-sidebar-brand">
          <ChatMark />
          <span>webmind<span className="brand-ai">.ai</span></span>
        </div>
        <button
          className="chat-new-button"
          type="button"
          onClick={onNewConversation}
          disabled={!canStartConversation || isCreatingConversation || isSending}
          title={canStartConversation ? "Start another conversation for the analyzed website" : "Analyze and index a website first"}
        >
          <span aria-hidden="true">＋</span>
          {isCreatingConversation ? "Starting..." : "New conversation"}
        </button>
        {!canStartConversation && (
          <p className="chat-sidebar-hint">To start a new chat, finish processing and indexing a website in the dashboard.</p>
        )}
        <div className="chat-sidebar-section">
          <span>RECENT CONVERSATIONS</span>
          {isLoadingConversations ? (
            <p className="chat-sidebar-empty" role="status">Loading…</p>
          ) : conversations.length ? (
            <ul className="chat-history-list">
              {conversations.map((conversation) => (
                <ConversationItem
                  key={conversation.conversation_id}
                  conversation={conversation}
                  active={conversation.conversation_id === activeConversation?.conversation_id}
                  isBusy={isSending}
                  onOpen={onOpenConversation}
                  onDelete={onDeleteConversation}
                />
              ))}
            </ul>
          ) : (
            <p className="chat-sidebar-empty">Your saved chats will appear here.</p>
          )}
        </div>
        <button
          className="chat-back-button"
          type="button"
          onClick={onBackToDashboard}
          disabled={isSending}
        >
          ← Website dashboard
        </button>
      </aside>

      <div className="chat-main">
        <header className="chat-main-header">
          <div className="chat-main-heading">
            <span className="chat-status-dot" />
            <div>
              <h1>{displayedWebsiteTitle}</h1>
              {displayedWebsiteUrl && (
                <a
                  href={displayedWebsiteUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  {displayedWebsiteUrl}
                </a>
              )}
            </div>
          </div>
          <span className={`chat-model-status ${llmStatus?.available ? "is-available" : "is-unavailable"}`}>
            {llmStatus?.available
              ? `Local model ready · ${llmStatus.model_name}`
              : llmStatus
                ? "Local model unavailable"
                : "Checking local model"}
          </span>
        </header>

        {conversationError && (
          <p className="chat-request-error" role="alert">{conversationError}</p>
        )}
        {!llmStatus?.available && llmStatus?.error && (
          <p className="chat-request-error" role="status">
            Answer generation is unavailable: {llmStatus.error}
          </p>
        )}

        <div className="chat-messages" aria-live="polite">
          {isLoadingConversation ? (
            <div className="chat-empty-state" role="status">Loading conversation…</div>
          ) : messages.length ? (
            <>
              {messages.map((message) => (
                <Message key={message.message_id} message={message} />
              ))}
              {isSending && (
                <div className="chat-generating" role="status">
                  <span className="button-spinner" />
                  Retrieving website context and generating an answer…
                </div>
              )}
            </>
          ) : (
            <div className="chat-empty-state">
              <ChatMark />
              <h2>
                {isCreatingConversation
                  ? "Starting your conversation…"
                  : "Ask this website a question"}
              </h2>
              <p>Answers use retrieved pages from this website. If the information is not there, WebMind AI will say so.</p>
              {isCreatingConversation && (
                <p className="chat-generating" role="status">
                  Saving your conversation…
                </p>
              )}
            </div>
          )}
        </div>

        <form className="chat-input-form" onSubmit={onSendMessage}>
          <label className="sr-only" htmlFor="chat-message">Your question</label>
          <textarea
            id="chat-message"
            value={messageDraft}
            onChange={(event) => onMessageDraftChange(event.target.value)}
            onKeyDown={(event) => {
              if (
                event.key === "Enter" &&
                !event.shiftKey &&
                !event.nativeEvent.isComposing
              ) {
                event.preventDefault();
                onSendMessage(event);
              }
            }}
            placeholder="Ask a question about this website..."
            maxLength={2000}
            rows={2}
            required
            disabled={
              isLoadingConversation ||
              isSending ||
              isCreatingConversation ||
              !canSendMessage
            }
          />
          <button
            type="submit"
            disabled={
              isSending ||
              isCreatingConversation ||
              isLoadingConversation ||
              !messageDraft.trim() ||
              !canSendMessage
            }
          >
            {isSending ? "Sending..." : "Send"}
            <span aria-hidden="true">↑</span>
          </button>
        </form>
        <p className="chat-input-note">
          Answers are grounded in the selected website&apos;s retrieved content.
        </p>
      </div>
    </section>
  );
}
