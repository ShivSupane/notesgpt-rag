/* NotesGPT Frontend Client (Vanilla JS, zero build step, BYOK Google Gemini) */

const STORAGE_API_URL = "notesgpt_api_url";
const STORAGE_SESSION_ID = "notesgpt_session_id";
const STORAGE_GEMINI_KEY = "notesgpt_gemini_api_key";
const STORAGE_GEMINI_MODEL = "notesgpt_gemini_model";
const STORAGE_THEME = "notesgpt_theme";
const isLocalSeparateFrontend =
  (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") &&
  window.location.port === "3000";
const DEFAULT_API_URL =
  window.location.protocol.startsWith("http") && !isLocalSeparateFrontend
    ? window.location.origin
    : "http://127.0.0.1:8000";

function generateSessionId() {
  const random = Math.random().toString(36).slice(2, 10);
  return `stu_${random}`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

const state = {
  apiUrl: (localStorage.getItem(STORAGE_API_URL) || DEFAULT_API_URL).replace(/\/+$/, ""),
  sessionId: localStorage.getItem(STORAGE_SESSION_ID) || generateSessionId(),
  geminiKey: localStorage.getItem(STORAGE_GEMINI_KEY) || "",
  geminiModel: localStorage.getItem(STORAGE_GEMINI_MODEL) || "auto",
  theme: localStorage.getItem(STORAGE_THEME) || "light",
  serverHasDefaultKey: false,
  keyVerified: null, // true | false | null
  documents: [],
  activeQuiz: null,
  quizAnswers: {},
};

localStorage.setItem(STORAGE_SESSION_ID, state.sessionId);

// DOM References
const themeToggleBtn = document.getElementById("themeToggleBtn");
const keyStatusBadge = document.getElementById("keyStatusBadge");
const keyStatusText = document.getElementById("keyStatusText");
const healthBadge = document.getElementById("healthBadge");
const healthText = document.getElementById("healthText");
const toggleSettingsBtn = document.getElementById("toggleSettingsBtn");
const settingsBar = document.getElementById("settingsBar");

const apiKeyInput = document.getElementById("apiKeyInput");
const toggleKeyVisibilityBtn = document.getElementById("toggleKeyVisibilityBtn");
const saveKeyBtn = document.getElementById("saveKeyBtn");
const clearKeyBtn = document.getElementById("clearKeyBtn");
const keyValidationAlert = document.getElementById("keyValidationAlert");
const modelSelect = document.getElementById("modelSelect");

const apiUrlInput = document.getElementById("apiUrlInput");
const sessionIdDisplay = document.getElementById("sessionIdDisplay");
const newSessionBtn = document.getElementById("newSessionBtn");
const saveSettingsBtn = document.getElementById("saveSettingsBtn");

const dropZone = document.getElementById("dropZone");
const pdfInput = document.getElementById("pdfInput");
const uploadStatus = document.getElementById("uploadStatus");
const docList = document.getElementById("docList");
const docCountBadge = document.getElementById("docCountBadge");

const globalAlert = document.getElementById("globalAlert");
const tabs = document.querySelectorAll(".tab");
const tabPanels = document.querySelectorAll(".tab-panel");

const qaHistory = document.getElementById("qaHistory");
const askForm = document.getElementById("askForm");
const questionInput = document.getElementById("questionInput");
const askBtn = document.getElementById("askBtn");

const summaryDocSelect = document.getElementById("summaryDocSelect");
const summarizeBtn = document.getElementById("summarizeBtn");
const summaryOutput = document.getElementById("summaryOutput");

const quizDocSelect = document.getElementById("quizDocSelect");
const generateQuizBtn = document.getElementById("generateQuizBtn");
const quizOutput = document.getElementById("quizOutput");

// Theme helper (true-black dark mode, zero blue tint)
function applyTheme(theme) {
  const isDark = theme === "dark";
  document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
  themeToggleBtn.textContent = isDark ? "Light Mode" : "Dark Mode";
  themeToggleBtn.setAttribute("aria-pressed", String(isDark));
  localStorage.setItem(STORAGE_THEME, isDark ? "dark" : "light");
  state.theme = isDark ? "dark" : "light";
}

// Settings panel helpers
function openSettings() {
  settingsBar.classList.remove("hidden");
  toggleSettingsBtn.setAttribute("aria-expanded", "true");
  toggleSettingsBtn.textContent = "Hide Settings";
}

function showKeyAlert(message, isOk) {
  keyValidationAlert.textContent = message;
  keyValidationAlert.className = `inline-alert ${isOk ? "ok" : "err"}`;
}

function clearKeyAlert() {
  keyValidationAlert.className = "inline-alert hidden";
  keyValidationAlert.textContent = "";
}

function updateKeyStatusBadge() {
  if (state.keyVerified === false) {
    keyStatusBadge.className = "status-pill status-offline";
    keyStatusText.textContent = "Invalid API Key";
  } else if (state.geminiKey) {
    keyStatusBadge.className = "status-pill status-online";
    keyStatusText.textContent = state.keyVerified ? "Key Verified" : "Key Set";
  } else if (state.serverHasDefaultKey) {
    keyStatusBadge.className = "status-pill status-warning";
    keyStatusText.textContent = "Add Your Key";
  } else {
    keyStatusBadge.className = "status-pill status-warning";
    keyStatusText.textContent = "API Key Needed";
  }
}

function populateModels(models) {
  if (!Array.isArray(models) || models.length === 0) return;
  const previous = state.geminiModel || "auto";
  const options = [`<option value="auto">Auto (recommended fallback)</option>`];
  for (const model of models) {
    options.push(`<option value="${escapeHtml(model)}">${escapeHtml(model)}</option>`);
  }
  modelSelect.innerHTML = options.join("");
  if (previous === "auto" || models.includes(previous)) {
    modelSelect.value = previous;
  } else {
    modelSelect.value = "auto";
    state.geminiModel = "auto";
    localStorage.setItem(STORAGE_GEMINI_MODEL, "auto");
  }
}

// Helper API wrapper
async function apiFetch(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("X-Session-ID", state.sessionId);
  if (state.geminiKey) {
    headers.set("X-Gemini-API-Key", state.geminiKey);
  }
  if (state.geminiModel) {
    headers.set("X-Gemini-Model", state.geminiModel);
  }

  const response = await fetch(`${state.apiUrl}${path}`, {
    ...options,
    headers,
  });

  let data = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    data = await response.json();
  }

  if (!response.ok) {
    const detail = data?.detail || `Request failed (${response.status})`;
    if (response.status === 401) {
      state.keyVerified = false;
      updateKeyStatusBadge();
      showAlert(`API Key Error: ${detail}`);
      openSettings();
    }
    throw new Error(detail);
  }
  return data;
}

function showAlert(message) {
  globalAlert.textContent = message;
  globalAlert.className = "alert alert-error";
}

function clearAlert() {
  globalAlert.className = "alert hidden";
  globalAlert.textContent = "";
}

// Health check
async function checkHealth() {
  healthBadge.className = "status-pill status-checking";
  healthText.textContent = "Checking API...";
  try {
    const data = await apiFetch("/health");
    healthBadge.className = "status-pill status-online";
    healthText.textContent = "API Online";
    state.serverHasDefaultKey = Boolean(data.gemini_configured);
    populateModels(data.available_models);
    updateKeyStatusBadge();
    if (!state.geminiKey && !state.serverHasDefaultKey) {
      openSettings();
    }
  } catch {
    healthBadge.className = "status-pill status-offline";
    healthText.textContent = "API Offline";
  }
}

// Verify & Save Google Gemini API Key
async function handleSaveAndVerifyKey() {
  clearAlert();
  clearKeyAlert();

  const rawKey = apiKeyInput.value.trim();
  if (!rawKey) {
    showKeyAlert("Please paste your Google Gemini API key.", false);
    return;
  }
  const nonGooglePrefixes = ["sk-", "gsk_", "xai-", "hf_", "pplx-"];
  if (rawKey.length < 20 || rawKey.includes(" ") || nonGooglePrefixes.some((p) => rawKey.startsWith(p))) {
    state.keyVerified = false;
    updateKeyStatusBadge();
    showKeyAlert(
      "Only Google Gemini API keys are accepted (e.g., AIza... or AQ....). Generate one free at Google AI Studio.",
      false
    );
    return;
  }

  saveKeyBtn.disabled = true;
  saveKeyBtn.textContent = "Verifying...";

  // Temporarily test with the typed key
  const previousKey = state.geminiKey;
  state.geminiKey = rawKey;

  try {
    const data = await apiFetch("/validate-key", { method: "POST" });
    populateModels(data.available_models);
    if (data.valid) {
      state.geminiKey = rawKey;
      state.keyVerified = true;
      localStorage.setItem(STORAGE_GEMINI_KEY, rawKey);
      updateKeyStatusBadge();
      showKeyAlert(data.message, true);
    } else {
      state.geminiKey = previousKey;
      state.keyVerified = false;
      updateKeyStatusBadge();
      showKeyAlert(data.message || "Google rejected this API key.", false);
      showAlert(`API Key Verification Failed: ${data.message || "Invalid key."}`);
    }
  } catch (err) {
    state.geminiKey = previousKey;
    state.keyVerified = false;
    updateKeyStatusBadge();
    showKeyAlert(err.message, false);
    showAlert(`API Key Verification Failed: ${err.message}`);
  } finally {
    saveKeyBtn.disabled = false;
    saveKeyBtn.textContent = "Verify & Save";
  }
}

function handleClearKey() {
  state.geminiKey = "";
  state.keyVerified = null;
  localStorage.removeItem(STORAGE_GEMINI_KEY);
  apiKeyInput.value = "";
  apiKeyInput.type = "password";
  toggleKeyVisibilityBtn.textContent = "Show";
  clearAlert();
  showKeyAlert("API key deleted from this browser.", true);
  updateKeyStatusBadge();
}

// Documents
function renderDocuments() {
  docCountBadge.textContent = String(state.documents.length);

  if (state.documents.length === 0) {
    docList.innerHTML = `<p class="empty-hint">No PDFs uploaded yet. Add lecture notes to get started.</p>`;
    summaryDocSelect.innerHTML = `<option value="">Upload a PDF first...</option>`;
    quizDocSelect.innerHTML = `<option value="">All uploaded documents</option>`;
    return;
  }

  docList.innerHTML = state.documents
    .map(
      (doc) => `
      <div class="doc-card">
        <div class="doc-info">
          <p class="doc-name">${escapeHtml(doc.file_name)}</p>
          <p class="doc-meta">${doc.pages_indexed.length} pages · ${doc.chunk_count} chunks</p>
        </div>
        <button class="btn btn-danger-ghost" data-delete-id="${escapeHtml(doc.document_id)}" type="button" title="Remove document">
          Remove
        </button>
      </div>
    `
    )
    .join("");

  const prevSummaryId = summaryDocSelect.value;
  summaryDocSelect.innerHTML = state.documents
    .map(
      (doc) => `<option value="${escapeHtml(doc.document_id)}">${escapeHtml(doc.file_name)}</option>`
    )
    .join("");
  if (state.documents.some((d) => d.document_id === prevSummaryId)) {
    summaryDocSelect.value = prevSummaryId;
  }

  const prevQuizId = quizDocSelect.value;
  quizDocSelect.innerHTML =
    `<option value="">All uploaded documents</option>` +
    state.documents
      .map(
        (doc) => `<option value="${escapeHtml(doc.document_id)}">${escapeHtml(doc.file_name)}</option>`
      )
      .join("");
  if (prevQuizId && state.documents.some((d) => d.document_id === prevQuizId)) {
    quizDocSelect.value = prevQuizId;
  }
}

async function loadDocuments() {
  try {
    const data = await apiFetch("/documents");
    state.documents = data.documents || [];
    renderDocuments();
  } catch (err) {
    showAlert(`Could not load documents: ${err.message}`);
  }
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (files.length === 0) return;

  clearAlert();
  uploadStatus.classList.remove("hidden");
  uploadStatus.innerHTML = `<div class="upload-item duplicate">Uploading ${files.length} file(s)...</div>`;

  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }

  try {
    const data = await apiFetch("/documents/upload", {
      method: "POST",
      body: formData,
    });

    uploadStatus.innerHTML = (data.results || [])
      .map(
        (item) => `
        <div class="upload-item ${escapeHtml(item.status)}">
          <strong>${escapeHtml(item.file_name)}</strong>: ${escapeHtml(item.status)} — ${escapeHtml(item.message)}
        </div>
      `
      )
      .join("");

    await loadDocuments();
  } catch (err) {
    uploadStatus.innerHTML = `<div class="upload-item failed">Upload failed: ${escapeHtml(err.message)}</div>`;
  } finally {
    pdfInput.value = "";
  }
}

async function deleteDocument(documentId) {
  clearAlert();
  try {
    await apiFetch(`/documents/${encodeURIComponent(documentId)}`, { method: "DELETE" });
    await loadDocuments();
  } catch (err) {
    showAlert(`Failed to remove document: ${err.message}`);
  }
}

// Citations renderer
function renderSourcesHtml(sources) {
  if (!sources || sources.length === 0) return "";
  return `
    <div class="sources-box">
      <p class="sources-title">Sources</p>
      ${sources
        .map(
          (src) => `
          <div class="source-item">
            <div class="source-meta">
              <span>${escapeHtml(src.file_name)} — Page ${escapeHtml(src.page_number)}</span>
              <span>Score: ${Number(src.relevance_score).toFixed(2)}</span>
            </div>
            <p class="source-excerpt">${escapeHtml(src.excerpt)}</p>
          </div>
        `
        )
        .join("")}
    </div>
  `;
}

// Ask Notes
async function handleAskSubmit(event) {
  event.preventDefault();
  clearAlert();

  const question = questionInput.value.trim();
  if (!question) return;

  const userBubble = document.createElement("div");
  userBubble.className = "message-user";
  userBubble.textContent = question;
  qaHistory.appendChild(userBubble);

  const aiBubble = document.createElement("div");
  aiBubble.className = "message-ai";
  aiBubble.innerHTML = `<p class="ai-answer">Searching your notes...</p>`;
  qaHistory.appendChild(aiBubble);

  questionInput.value = "";
  askBtn.disabled = true;
  qaHistory.scrollTop = qaHistory.scrollHeight;

  try {
    const data = await apiFetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    const badgeClass = data.grounded ? "ground-yes" : "ground-no";
    const badgeLabel = data.grounded ? "Grounded in Notes" : "Not Found in Notes";

    aiBubble.innerHTML = `
      <div class="ai-header">
        <span class="ground-badge ${badgeClass}">${badgeLabel}</span>
      </div>
      <p class="ai-answer">${escapeHtml(data.answer)}</p>
      ${renderSourcesHtml(data.sources)}
    `;
  } catch (err) {
    aiBubble.innerHTML = `
      <div class="ai-header">
        <span class="ground-badge ground-no">Error</span>
      </div>
      <p class="ai-answer">${escapeHtml(err.message)}</p>
    `;
  } finally {
    askBtn.disabled = false;
    qaHistory.scrollTop = qaHistory.scrollHeight;
  }
}

// Summarize Notes
async function handleSummarize() {
  clearAlert();
  const documentId = summaryDocSelect.value;
  if (!documentId) {
    showAlert("Please upload and select a PDF document to summarize.");
    return;
  }

  summarizeBtn.disabled = true;
  summaryOutput.innerHTML = `<p class="loading-inline">Generating summary from uploaded document...</p>`;

  try {
    const data = await apiFetch("/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ document_id: documentId }),
    });

    const conceptsHtml = (data.important_concepts || [])
      .map((c) => `<span class="chip">${escapeHtml(c)}</span>`)
      .join("");

    const defsHtml = (data.key_definitions || [])
      .map(
        (d) => `
        <div class="def-card">
          <p class="def-term">
            <span>${escapeHtml(d.term)}</span>
            <span class="def-page">Page ${escapeHtml(d.page_number)}</span>
          </p>
          <p class="def-text">${escapeHtml(d.definition)}</p>
        </div>
      `
      )
      .join("");

    const pointsHtml = (data.revision_points || [])
      .map((p) => `<li>${escapeHtml(p)}</li>`)
      .join("");

    summaryOutput.innerHTML = `
      <div class="summary-section">
        <h3>Short Summary — ${escapeHtml(data.file_name)}</h3>
        <p>${escapeHtml(data.short_summary)}</p>
      </div>
      ${
        conceptsHtml
          ? `<div class="summary-section"><h3>Important Concepts</h3><div class="chip-list">${conceptsHtml}</div></div>`
          : ""
      }
      ${
        defsHtml
          ? `<div class="summary-section"><h3>Key Definitions</h3><div class="def-grid">${defsHtml}</div></div>`
          : ""
      }
      ${
        pointsHtml
          ? `<div class="summary-section"><h3>Revision Points</h3><ul class="bullet-list">${pointsHtml}</ul></div>`
          : ""
      }
      ${renderSourcesHtml(data.sources)}
    `;
  } catch (err) {
    summaryOutput.innerHTML = `<p class="empty-hint">Failed to summarize: ${escapeHtml(err.message)}</p>`;
  } finally {
    summarizeBtn.disabled = false;
  }
}

// Quiz Generation & Submission
function renderActiveQuiz() {
  const quiz = state.activeQuiz;
  if (!quiz) return;

  const answeredCount = Object.keys(state.quizAnswers).length;
  const cardsHtml = quiz.questions
    .map(
      (q, idx) => `
      <div class="quiz-card" data-question-id="${escapeHtml(q.question_id)}">
        <p class="quiz-q">${idx + 1}. ${escapeHtml(q.question)}</p>
        <div class="quiz-options">
          ${q.options
            .map(
              (opt) => `
              <label class="quiz-option">
                <input
                  type="radio"
                  name="quiz_${escapeHtml(q.question_id)}"
                  value="${escapeHtml(opt.label)}"
                  ${state.quizAnswers[q.question_id] === opt.label ? "checked" : ""}
                />
                <span><strong>${escapeHtml(opt.label)}.</strong> ${escapeHtml(opt.text)}</span>
              </label>
            `
            )
            .join("")}
        </div>
      </div>
    `
    )
    .join("");

  quizOutput.innerHTML = `
    <p class="empty-hint" style="text-align:left; padding-top:0;">
      Source: <strong>${escapeHtml((quiz.source_files || []).join(", "))}</strong>
    </p>
    ${cardsHtml}
    <div class="quiz-footer">
      <span id="quizProgress" class="doc-meta">${answeredCount} / ${quiz.question_count} answered</span>
      <button id="submitQuizBtn" class="btn btn-primary" type="button" ${answeredCount < quiz.question_count ? "disabled" : ""}>
        Submit Quiz
      </button>
    </div>
  `;

  quizOutput.querySelectorAll('input[type="radio"]').forEach((input) => {
    input.addEventListener("change", (e) => {
      const card = e.target.closest(".quiz-card");
      const qid = card.getAttribute("data-question-id");
      state.quizAnswers[qid] = e.target.value;
      const count = Object.keys(state.quizAnswers).length;
      const progress = document.getElementById("quizProgress");
      const submitBtn = document.getElementById("submitQuizBtn");
      if (progress) progress.textContent = `${count} / ${quiz.question_count} answered`;
      if (submitBtn) submitBtn.disabled = count < quiz.question_count;
    });
  });

  const submitBtn = document.getElementById("submitQuizBtn");
  if (submitBtn) {
    submitBtn.addEventListener("click", handleSubmitQuiz);
  }
}

async function handleGenerateQuiz() {
  clearAlert();
  if (state.documents.length === 0) {
    showAlert("Please upload at least one PDF document before generating a quiz.");
    return;
  }

  generateQuizBtn.disabled = true;
  quizOutput.innerHTML = `<p class="loading-inline">Generating a 5-question quiz from your notes...</p>`;

  const selectedDocId = quizDocSelect.value;
  const payload = selectedDocId ? { document_ids: [selectedDocId] } : {};

  try {
    const data = await apiFetch("/quiz/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.activeQuiz = data;
    state.quizAnswers = {};
    renderActiveQuiz();
  } catch (err) {
    quizOutput.innerHTML = `<p class="empty-hint">Failed to generate quiz: ${escapeHtml(err.message)}</p>`;
  } finally {
    generateQuizBtn.disabled = false;
  }
}

async function handleSubmitQuiz() {
  if (!state.activeQuiz) return;
  clearAlert();

  const submitBtn = document.getElementById("submitQuizBtn");
  if (submitBtn) submitBtn.disabled = true;

  const answers = Object.entries(state.quizAnswers).map(([question_id, selected_option]) => ({
    question_id,
    selected_option,
  }));

  try {
    const data = await apiFetch("/quiz/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        quiz_id: state.activeQuiz.quiz_id,
        answers,
      }),
    });

    const resultsHtml = (data.results || [])
      .map(
        (r, idx) => `
        <div class="quiz-card ${r.is_correct ? "correct" : "incorrect"}">
          <p class="quiz-q">
            ${idx + 1}. ${escapeHtml(r.question)}
          </p>
          <p class="doc-meta">
            Your answer: <strong>${escapeHtml(r.selected_option || "—")}</strong> ·
            Correct answer: <strong>${escapeHtml(r.correct_option)}</strong> ·
            <strong>${r.is_correct ? "Correct" : "Incorrect"}</strong>
          </p>
          <div class="quiz-explanation">
            ${escapeHtml(r.explanation)}<br />
            <span class="quiz-ref">${escapeHtml(r.file_name)} — Page ${escapeHtml(r.page_number)}</span>
          </div>
        </div>
      `
      )
      .join("");

    quizOutput.innerHTML = `
      <div class="score-banner">
        <div>
          <span class="score-value">Score: ${data.score} / ${data.total_questions}</span>
          <span class="doc-meta" style="margin-left: 0.5rem;">(${data.percentage}%)</span>
        </div>
        <button id="retakeQuizBtn" class="btn btn-ghost btn-sm" type="button">New Quiz</button>
      </div>
      ${resultsHtml}
    `;

    const retakeBtn = document.getElementById("retakeQuizBtn");
    if (retakeBtn) retakeBtn.addEventListener("click", handleGenerateQuiz);
  } catch (err) {
    showAlert(`Failed to submit quiz: ${err.message}`);
    if (submitBtn) submitBtn.disabled = false;
  }
}

// Event Listeners
tabs.forEach((tabBtn) => {
  tabBtn.addEventListener("click", () => {
    const target = tabBtn.getAttribute("data-tab");
    tabs.forEach((b) => {
      const active = b === tabBtn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    tabPanels.forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${target}`);
    });
  });
});

toggleSettingsBtn.addEventListener("click", () => {
  const isHidden = settingsBar.classList.toggle("hidden");
  toggleSettingsBtn.setAttribute("aria-expanded", String(!isHidden));
  toggleSettingsBtn.textContent = isHidden ? "Settings" : "Hide Settings";
});

themeToggleBtn.addEventListener("click", () => {
  applyTheme(state.theme === "dark" ? "light" : "dark");
});

keyStatusBadge.addEventListener("click", openSettings);

toggleKeyVisibilityBtn.addEventListener("click", () => {
  const hidden = apiKeyInput.type === "password";
  apiKeyInput.type = hidden ? "text" : "password";
  toggleKeyVisibilityBtn.textContent = hidden ? "Hide" : "Show";
});

saveKeyBtn.addEventListener("click", handleSaveAndVerifyKey);
clearKeyBtn.addEventListener("click", handleClearKey);

modelSelect.addEventListener("change", () => {
  state.geminiModel = modelSelect.value;
  localStorage.setItem(STORAGE_GEMINI_MODEL, state.geminiModel);
});

if (saveSettingsBtn) {
  saveSettingsBtn.addEventListener("click", () => {
    const newUrl = (apiUrlInput?.value || DEFAULT_API_URL).trim().replace(/\/+$/, "");
    state.apiUrl = newUrl;
    localStorage.setItem(STORAGE_API_URL, state.apiUrl);
    clearAlert();
    checkHealth();
    loadDocuments();
  });
}

if (newSessionBtn) {
  newSessionBtn.addEventListener("click", () => {
    state.sessionId = generateSessionId();
    localStorage.setItem(STORAGE_SESSION_ID, state.sessionId);
    if (sessionIdDisplay) sessionIdDisplay.textContent = state.sessionId;
    state.activeQuiz = null;
    state.quizAnswers = {};
    quizOutput.innerHTML = `<p class="empty-hint">Generate a 5-question multiple-choice quiz from your study materials.</p>`;
    summaryOutput.innerHTML = `<p class="empty-hint">Choose an uploaded PDF and click <strong>Summarize Document</strong>.</p>`;
    loadDocuments();
  });
}

pdfInput.addEventListener("change", (e) => uploadFiles(e.target.files));

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  uploadFiles(e.dataTransfer.files);
});

docList.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-delete-id]");
  if (btn) {
    deleteDocument(btn.getAttribute("data-delete-id"));
  }
});

askForm.addEventListener("submit", handleAskSubmit);
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    askForm.requestSubmit();
  }
});

summarizeBtn.addEventListener("click", handleSummarize);
generateQuizBtn.addEventListener("click", handleGenerateQuiz);

// Initialize (settings panel stays visible on load; saved credentials persist across refresh)
applyTheme(state.theme);
if (apiUrlInput) apiUrlInput.value = state.apiUrl;
apiKeyInput.value = state.geminiKey;
modelSelect.value = state.geminiModel;
if (sessionIdDisplay) sessionIdDisplay.textContent = state.sessionId;
openSettings();
updateKeyStatusBadge();
checkHealth();
loadDocuments();
