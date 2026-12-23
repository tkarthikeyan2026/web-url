const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "";

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${apiBaseUrl}${path}`, options);
  } catch {
    throw new Error(
      "Could not connect to WebMind AI. Check that the backend is running.",
    );
  }

  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg).join(" ")
      : detail;
    throw new Error(message || `Request failed with status ${response.status}.`);
  }
  return body;
}

export function getApplicationStatus() {
  return request("/api/status");
}

export function analyzeWebsite(url) {
  return request("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
}

export function getCrawlStatus(jobId) {
  return request(`/api/status/${encodeURIComponent(jobId)}`);
}

export function getCrawlPages(jobId) {
  return request(`/api/pages/${encodeURIComponent(jobId)}`);
}

export function startContentProcessing(jobId) {
  return request(`/api/process/${encodeURIComponent(jobId)}`, {
    method: "POST",
  });
}

export function getContentProcessingStatus(jobId) {
  return request(`/api/process/status/${encodeURIComponent(jobId)}`);
}

export function createSearchIndex(jobId) {
  return request(`/api/index/${encodeURIComponent(jobId)}`, {
    method: "POST",
  });
}

export function getRetrievalStatus(jobId) {
  return request(`/api/retrieve/status/${encodeURIComponent(jobId)}`);
}

export function retrieveInformation(jobId, question, topK = 5) {
  return request(`/api/retrieve/${encodeURIComponent(jobId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, top_k: topK }),
  });
}

export function getLLMStatus() {
  return request("/api/llm/status");
}

export function generateAnswer(jobId, question) {
  return request(`/api/answer/${encodeURIComponent(jobId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
}

export function listConversations() {
  return request("/api/conversations");
}

export function createConversation(jobId) {
  return request("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ job_id: jobId }),
  });
}

export function getConversation(conversationId) {
  return request(`/api/conversations/${encodeURIComponent(conversationId)}`);
}

export function sendConversationMessage(conversationId, message) {
  return request(
    `/api/conversations/${encodeURIComponent(conversationId)}/messages`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    },
  );
}

export function deleteConversation(conversationId) {
  return request(`/api/conversations/${encodeURIComponent(conversationId)}`, {
    method: "DELETE",
  });
}
