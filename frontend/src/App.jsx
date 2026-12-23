import { useEffect, useRef, useState } from "react";

import AnalyzedPages from "./components/AnalyzedPages.jsx";
import ChatWorkspace from "./components/ChatWorkspace.jsx";
import ChatPreview from "./components/ChatPreview.jsx";
import ConversationHistory from "./components/ConversationHistory.jsx";
import FeatureCard from "./components/FeatureCard.jsx";
import ProcessingPanel from "./components/ProcessingPanel.jsx";
import StatusPanel from "./components/StatusPanel.jsx";
import {
  analyzeWebsite,
  getContentProcessingStatus,
  getApplicationStatus,
  getCrawlPages,
  getCrawlStatus,
  startContentProcessing,
  createSearchIndex,
  getRetrievalStatus,
  retrieveInformation,
  getLLMStatus,
  generateAnswer,
  listConversations,
  createConversation,
  getConversation,
  sendConversationMessage,
  deleteConversation,
} from "./services/api.js";

const features = [
  {
    icon: "↗",
    title: "Website-aware answers",
    description: "Get clear responses grounded in the content you care about.",
    tone: "icon-lilac",
  },
  {
    icon: "⌕",
    title: "Less searching",
    description: "Find the details you need without digging through every page.",
    tone: "icon-mint",
  },
  {
    icon: "◷",
    title: "Your context, in one place",
    description: "Keep website conversations organized and easy to revisit.",
    tone: "icon-peach",
  },
];

function BrandMark() {
  return (
    <span className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 32 32" fill="none">
        <path
          d="M7.1 20.8 12 7l4 11.1L20.1 7l4.8 13.8"
          stroke="currentColor"
          strokeWidth="2.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx="23.8" cy="24" r="2.1" fill="currentColor" />
      </svg>
    </span>
  );
}

function LinkIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path
        d="M8.2 11.8 11.8 8.2M6.5 13.5l-1.2 1.2a3.1 3.1 0 0 1-4.4-4.4l3-3a3.1 3.1 0 0 1 4.4 0M13.5 6.5l1.2-1.2a3.1 3.1 0 0 1 4.4 4.4l-3 3a3.1 3.1 0 0 1-4.4 0"
        transform="translate(1 1)"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
    </svg>
  );
}

export default function App() {
  const [url, setUrl] = useState("");
  const [backendConnected, setBackendConnected] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysis, setAnalysis] = useState(null);
  const [crawlStatus, setCrawlStatus] = useState(null);
  const [pages, setPages] = useState([]);
  const [crawlError, setCrawlError] = useState("");
  const [processingStatus, setProcessingStatus] = useState(null);
  const [isStartingProcessing, setIsStartingProcessing] = useState(false);
  const [processingError, setProcessingError] = useState("");
  const [indexStatus, setIndexStatus] = useState(null);
  const [isCreatingIndex, setIsCreatingIndex] = useState(false);
  const [indexError, setIndexError] = useState("");
  const [retrievalAvailability, setRetrievalAvailability] = useState(null);
  const [retrievalQuestion, setRetrievalQuestion] = useState("");
  const [retrievalResponse, setRetrievalResponse] = useState(null);
  const [isRetrieving, setIsRetrieving] = useState(false);
  const [retrievalError, setRetrievalError] = useState("");
  const [llmStatus, setLLMStatus] = useState(null);
  const [answerResponse, setAnswerResponse] = useState(null);
  const [isGeneratingAnswer, setIsGeneratingAnswer] = useState(false);
  const [answerError, setAnswerError] = useState("");
  const [conversations, setConversations] = useState([]);
  const [isLoadingConversations, setIsLoadingConversations] = useState(true);
  const [isChatWorkspaceOpen, setIsChatWorkspaceOpen] = useState(false);
  const [chatJobId, setChatJobId] = useState(null);
  const [activeConversationId, setActiveConversationId] = useState(null);
  const [activeConversation, setActiveConversation] = useState(null);
  const [isLoadingConversation, setIsLoadingConversation] = useState(false);
  const [messageDraft, setMessageDraft] = useState("");
  const [isSendingMessage, setIsSendingMessage] = useState(false);
  const [isCreatingConversation, setIsCreatingConversation] = useState(false);
  const [conversationError, setConversationError] = useState("");
  const [error, setError] = useState("");
  const submissionLockRef = useRef(false);
  const conversationCreationLockRef = useRef(false);

  const readyWebsiteJobId =
    analysis?.job_id &&
    ["completed", "completed_with_errors"].includes(crawlStatus?.status) &&
    ["completed", "completed_with_errors"].includes(
      processingStatus?.processing_status,
    ) &&
    indexStatus?.index_status === "ready"
      ? analysis.job_id
      : null;

  useEffect(() => {
    let active = true;
    getApplicationStatus()
      .then(() => {
        if (active) setBackendConnected(true);
      })
      .catch(() => {
        if (active) setBackendConnected(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    listConversations()
      .then((result) => {
        if (active) setConversations(result.conversations);
      })
      .catch((requestError) => {
        if (active) setConversationError(requestError.message);
      })
      .finally(() => {
        if (active) setIsLoadingConversations(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    getLLMStatus()
      .then((result) => {
        if (active) setLLMStatus(result);
      })
      .catch((requestError) => {
        if (active) {
          setLLMStatus({
            available: false,
            connection_status: "unavailable",
            error: requestError.message,
          });
        }
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!analysis?.job_id) return undefined;

    let active = true;
    let timeoutId;
    async function refreshCrawl() {
      try {
        const [statusResult, pagesResult] = await Promise.all([
          getCrawlStatus(analysis.job_id),
          getCrawlPages(analysis.job_id),
        ]);
        if (!active) return;

        setCrawlStatus(statusResult);
        setPages(pagesResult.pages);
        setCrawlError("");
        if (!["completed", "completed_with_errors", "failed"].includes(statusResult.status)) {
          timeoutId = window.setTimeout(refreshCrawl, 1000);
        }
      } catch (requestError) {
        if (active) setCrawlError(requestError.message);
      }
    }

    refreshCrawl();
    return () => {
      active = false;
      window.clearTimeout(timeoutId);
    };
  }, [analysis?.job_id]);

  useEffect(() => {
    if (!analysis?.job_id || !processingStatus) return undefined;
    if (
      ["completed", "completed_with_errors", "failed"].includes(
        processingStatus.processing_status,
      )
    ) {
      return undefined;
    }

    let active = true;
    let timeoutId;
    async function refreshProcessing() {
      try {
        const result = await getContentProcessingStatus(analysis.job_id);
        if (!active) return;
        setProcessingStatus(result);
        setProcessingError("");
        if (!["completed", "completed_with_errors", "failed"].includes(result.processing_status)) {
          timeoutId = window.setTimeout(refreshProcessing, 1000);
        }
      } catch (requestError) {
        if (active) setProcessingError(requestError.message);
      }
    }

    timeoutId = window.setTimeout(refreshProcessing, 500);
    return () => {
      active = false;
      window.clearTimeout(timeoutId);
    };
  }, [analysis?.job_id, processingStatus?.processing_status]);

  async function handleAnalyze(event) {
    event.preventDefault();
    setError("");
    setCrawlError("");
    setCrawlStatus(null);
    setPages([]);
    setProcessingStatus(null);
    setProcessingError("");
    setIndexStatus(null);
    setIndexError("");
    setRetrievalAvailability(null);
    setRetrievalQuestion("");
    setRetrievalResponse(null);
    setRetrievalError("");
    setAnswerResponse(null);
    setAnswerError("");
    setIsChatWorkspaceOpen(false);
    setChatJobId(null);
    setActiveConversationId(null);
    setActiveConversation(null);
    setAnalysis(null);
    setIsAnalyzing(true);

    try {
      const result = await analyzeWebsite(url.trim());
      setAnalysis(result);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setIsAnalyzing(false);
    }
  }

  async function handleProcessContent() {
    if (!analysis?.job_id) return;
    setProcessingError("");
    setIsStartingProcessing(true);
    try {
      const result = await startContentProcessing(analysis.job_id);
      setProcessingStatus(result);
    } catch (requestError) {
      setProcessingError(requestError.message);
    } finally {
      setIsStartingProcessing(false);
    }
  }

  async function handleCreateIndex() {
    if (!analysis?.job_id) return;
    setIndexError("");
    setIsCreatingIndex(true);
    try {
      const result = await createSearchIndex(analysis.job_id);
      setIndexStatus(result);
      setRetrievalResponse(null);
      setRetrievalError("");
      setAnswerResponse(null);
      setAnswerError("");
      try {
        setRetrievalAvailability(await getRetrievalStatus(analysis.job_id));
      } catch (requestError) {
        setRetrievalError(requestError.message);
      }
    } catch (requestError) {
      setIndexError(requestError.message);
    } finally {
      setIsCreatingIndex(false);
    }
  }

  async function handleRetrieve(event) {
    event.preventDefault();
    if (!analysis?.job_id) return;
    setRetrievalError("");
    setRetrievalResponse(null);
    setAnswerResponse(null);
    setAnswerError("");
    setIsRetrieving(true);
    try {
      const result = await retrieveInformation(
        analysis.job_id,
        retrievalQuestion,
      );
      setRetrievalResponse(result);
    } catch (requestError) {
      setRetrievalError(requestError.message);
    } finally {
      setIsRetrieving(false);
    }
  }

  function handleQuestionChange(value) {
    setRetrievalQuestion(value);
    setAnswerResponse(null);
    setAnswerError("");
  }

  async function handleGenerateAnswer() {
    if (!analysis?.job_id) return;
    setAnswerError("");
    setAnswerResponse(null);
    setIsGeneratingAnswer(true);
    try {
      const result = await generateAnswer(analysis.job_id, retrievalQuestion);
      setAnswerResponse(result);
    } catch (requestError) {
      setAnswerError(requestError.message);
    } finally {
      setIsGeneratingAnswer(false);
    }
  }

  async function handleStartConversation() {
    const targetJobId =
      readyWebsiteJobId ??
      activeConversation?.job_id ??
      chatJobId ??
      conversations[0]?.job_id;
    if (!targetJobId || submissionLockRef.current) return;
    setConversationError("");
    setChatJobId(targetJobId);
    setActiveConversationId(null);
    setActiveConversation(null);
    setMessageDraft("");
    setIsChatWorkspaceOpen(true);
  }

  async function handleOpenConversation(conversationId) {
    if (submissionLockRef.current) return;
    setConversationError("");
    const summary = conversations.find(
      (item) => item.conversation_id === conversationId,
    );
    if (summary) setChatJobId(summary.job_id);
    setIsChatWorkspaceOpen(true);
    setActiveConversationId(conversationId);
    setActiveConversation(null);
    setMessageDraft("");
    setIsLoadingConversation(true);
    try {
      const conversation = await getConversation(conversationId);
      setActiveConversation(conversation);
      setChatJobId(conversation.job_id);
    } catch (requestError) {
      setConversationError(requestError.message);
      setActiveConversationId(null);
      setIsChatWorkspaceOpen(false);
    } finally {
      setIsLoadingConversation(false);
    }
  }

  async function handleDeleteConversation(conversationId) {
    if (submissionLockRef.current) return;
    setConversationError("");
    try {
      await deleteConversation(conversationId);
      setConversations((current) =>
        current.filter((item) => item.conversation_id !== conversationId),
      );
      if (activeConversationId === conversationId) {
        setActiveConversationId(null);
        setActiveConversation(null);
        setMessageDraft("");
      }
    } catch (requestError) {
      setConversationError(requestError.message);
    }
  }

  async function handleSendConversationMessage(event) {
    event.preventDefault();
    if (
      submissionLockRef.current ||
      isLoadingConversation ||
      isSendingMessage ||
      isCreatingConversation ||
      !messageDraft.trim()
    ) {
      return;
    }

    const message = messageDraft.trim();
    const targetJobId = activeConversation?.job_id ?? chatJobId;
    if (!activeConversationId && !targetJobId) return;

    submissionLockRef.current = true;
    let conversationId = activeConversationId;
    let createdConversation = null;

    setConversationError("");
    setIsSendingMessage(true);

    if (!conversationId) {
      if (conversationCreationLockRef.current) {
        submissionLockRef.current = false;
        return;
      }

      conversationCreationLockRef.current = true;
      setIsCreatingConversation(true);
      try {
        createdConversation = await createConversation(targetJobId);
        conversationId = createdConversation.conversation_id;
        setActiveConversationId(conversationId);
        setActiveConversation(createdConversation);
        setConversations((current) => [
          createdConversation,
          ...current.filter(
            (item) => item.conversation_id !== createdConversation.conversation_id,
          ),
        ]);
        setMessageDraft("");
      } catch (requestError) {
        setConversationError(requestError.message);
        submissionLockRef.current = false;
        setIsSendingMessage(false);
        return;
      } finally {
        conversationCreationLockRef.current = false;
        setIsCreatingConversation(false);
      }
    }

    const pendingMessage = {
      message_id: `pending-${Date.now()}`,
      role: "user",
      content: message,
      created_at: new Date().toISOString(),
    };
    const conversationBase = createdConversation ?? activeConversation;
    if (!createdConversation) setMessageDraft("");
    setActiveConversation((current) => {
      const conversation = current ?? conversationBase;
      return {
        ...conversation,
        messages: [...(conversation?.messages ?? []), pendingMessage],
      };
    });

    try {
      const result = await sendConversationMessage(conversationId, message);
      setActiveConversation(result.conversation);
      setConversations((current) => [
        result.conversation,
        ...current.filter(
          (item) => item.conversation_id !== result.conversation.conversation_id,
        ),
      ]);
    } catch (requestError) {
      setConversationError(requestError.message);
      try {
        const latest = await getConversation(conversationId);
        setActiveConversation(latest);
        setConversations((current) => [
          latest,
          ...current.filter((item) => item.conversation_id !== latest.conversation_id),
        ]);
      } catch {
        setConversationError(
          `${requestError.message} The saved conversation could not be refreshed.`,
        );
        setActiveConversation((current) => ({
          ...current,
          messages: (current?.messages ?? []).filter(
            (item) => !item.message_id.startsWith("pending-"),
          ),
        }));
      }
    } finally {
      submissionLockRef.current = false;
      setIsSendingMessage(false);
    }
  }

  function handleBackToDashboard() {
    if (submissionLockRef.current) return;
    setIsChatWorkspaceOpen(false);
    setActiveConversationId(null);
    setActiveConversation(null);
    setMessageDraft("");
    setConversationError("");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="WebMind AI home">
          <BrandMark />
          <span>webmind<span className="brand-ai">.ai</span></span>
        </a>
        <div className="topbar-right">
          <span className="beta-badge">BETA</span>
          <span className="topbar-divider" />
          <span className="topbar-caption">Your website knowledge, unlocked</span>
          <span
            className={`connection-indicator ${backendConnected ? "connected" : ""}`}
            title={backendConnected ? "Backend connected" : "Backend not connected"}
            aria-label={backendConnected ? "Backend connected" : "Backend not connected"}
          />
        </div>
      </header>

      <main>
        {isChatWorkspaceOpen ? (
          <ChatWorkspace
            conversations={conversations}
            activeConversation={activeConversation}
            chatJobId={chatJobId}
            websiteTitle={
              pages.find((page) => page.title)?.title ??
              crawlStatus?.website_url ??
              analysis?.url ??
              ""
            }
            websiteUrl={crawlStatus?.website_url ?? analysis?.url ?? ""}
            isLoadingConversation={isLoadingConversation}
            isLoadingConversations={isLoadingConversations}
            conversationError={conversationError}
            llmStatus={llmStatus}
            messageDraft={messageDraft}
            isSending={isSendingMessage}
            isCreatingConversation={isCreatingConversation}
            canStartConversation={Boolean(
              readyWebsiteJobId ||
                chatJobId ||
                activeConversation?.job_id ||
                conversations[0]?.job_id,
            )}
            onNewConversation={handleStartConversation}
            onOpenConversation={handleOpenConversation}
            onDeleteConversation={handleDeleteConversation}
            onBackToDashboard={handleBackToDashboard}
            onMessageDraftChange={setMessageDraft}
            onSendMessage={handleSendConversationMessage}
          />
        ) : (
          <>
        <section className="hero-section">
          <div className="hero-copy">
            <div className="hero-kicker">
              <span className="kicker-sparkle" aria-hidden="true">✳</span>
              A smarter way to explore the web
            </div>
            <h1>
              Understand any
              <br />
              website <span>with AI.</span>
            </h1>
            <p className="hero-subtitle">
              Enter a public website URL to extract content from up to 20
              internal pages.
            </p>

            <form className="analyze-form" onSubmit={handleAnalyze}>
              <label className="sr-only" htmlFor="website-url">
                Website URL
              </label>
              <span className="url-icon"><LinkIcon /></span>
              <input
                id="website-url"
                type="url"
                placeholder="https://example.com"
                value={url}
                onChange={(event) => setUrl(event.target.value)}
                required
                aria-describedby={error ? "analyze-error" : "analyze-help"}
              />
              <button type="submit" disabled={isAnalyzing}>
                {isAnalyzing ? (
                  <>
                    <span className="button-spinner" />
                    Starting crawl
                  </>
                ) : (
                  <>
                    Analyze website
                    <span aria-hidden="true">→</span>
                  </>
                )}
              </button>
            </form>
            {error ? (
              <p className="form-message error-message" id="analyze-error" role="alert">
                {error}
              </p>
            ) : analysis ? (
              <p className="form-message success-message" role="status">
                Crawl started. Progress and extracted pages will appear below.
              </p>
            ) : (
              <p className="form-message helper-message" id="analyze-help">
                <span aria-hidden="true">⌑</span>
                Crawling is limited to this domain and respects robots.txt.
              </p>
            )}
          </div>

          <div className="hero-decoration" aria-hidden="true">
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <div className="orbit-core"><BrandMark /></div>
            <span className="orbit-dot dot-one" />
            <span className="orbit-dot dot-two" />
            <span className="orbit-dot dot-three" />
            <span className="decoration-star star-one">✳</span>
            <span className="decoration-star star-two">✦</span>
          </div>
        </section>

        <div className="dashboard-grid">
          <div className="dashboard-main">
            <div className="section-heading features-heading">
              <div>
                <p className="eyebrow">Built for better browsing</p>
                <h2>Make every website make sense</h2>
              </div>
              <span className="coming-label">WHAT&apos;S AHEAD</span>
            </div>
            <div className="features-grid">
              {features.map((feature) => (
                <FeatureCard key={feature.title} {...feature} />
              ))}
            </div>
            <ChatPreview />
            <AnalyzedPages pages={pages} crawlStatus={crawlStatus} />
            <ProcessingPanel
              crawlStatus={crawlStatus}
              processingStatus={processingStatus}
              isStarting={isStartingProcessing}
              error={processingError}
              onStart={handleProcessContent}
              indexStatus={indexStatus}
              isCreatingIndex={isCreatingIndex}
              indexError={indexError}
              onCreateIndex={handleCreateIndex}
              retrievalAvailability={retrievalAvailability}
              retrievalQuestion={retrievalQuestion}
              onRetrievalQuestionChange={handleQuestionChange}
              retrievalResponse={retrievalResponse}
              isRetrieving={isRetrieving}
              retrievalError={retrievalError}
              onRetrieve={handleRetrieve}
              llmStatus={llmStatus}
              answerResponse={answerResponse}
              isGeneratingAnswer={isGeneratingAnswer}
              answerError={answerError}
              onGenerateAnswer={handleGenerateAnswer}
              onStartChat={handleStartConversation}
              isCreatingChat={isCreatingConversation}
            />
          </div>

          <aside className="dashboard-side">
            <StatusPanel
              backendConnected={backendConnected}
              crawlStatus={crawlStatus}
              crawlError={crawlError}
            />
            <ConversationHistory
              conversations={conversations}
              activeConversationId={activeConversationId}
              isLoading={isLoadingConversations}
              error={conversationError}
              onOpen={handleOpenConversation}
              onDelete={handleDeleteConversation}
              onNew={handleStartConversation}
              isCreating={isCreatingConversation}
            />
          </aside>
        </div>
          </>
        )}
      </main>

      <footer className="footer">
        <a className="footer-brand" href="#" aria-label="WebMind AI home">
          <BrandMark />
          <span>webmind<span className="brand-ai">.ai</span></span>
        </a>
        <span>Thoughtful answers start with better context.</span>
        <span className="footer-phase">PHASE 7 · WEBSITE CHAT</span>
      </footer>
    </div>
  );
}
