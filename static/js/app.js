"use strict";

const els = {
  input: document.getElementById("inputText"),
  charCount: document.getElementById("charCount"),
  summarizeBtn: document.getElementById("summarizeBtn"),
  summarizeLabel: document.getElementById("summarizeLabel"),
  spinner: document.getElementById("spinner"),
  clearBtn: document.getElementById("clearBtn"),
  copyBtn: document.getElementById("copyBtn"),
  summaryText: document.getElementById("summaryText"),
  placeholder: document.getElementById("placeholder"),
  note: document.getElementById("note"),
  error: document.getElementById("error"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  timeLabel: document.getElementById("timeLabel"),
  cudaLabel: document.getElementById("cudaLabel"),
  cudaSub: document.getElementById("cudaSub"),
  tokenMeta: document.getElementById("tokenMeta"),
  tokenIn: document.getElementById("tokenIn"),
  tokenOut: document.getElementById("tokenOut"),
  tokenReduction: document.getElementById("tokenReduction"),
  lengthBtns: Array.from(document.querySelectorAll(".length-btn")),
  themeBtn: document.getElementById("themeBtn"),
};

let lastSummary = "";
let currentLength = "medium";

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("ts-theme", theme);
}

function initTheme() {
  const saved = localStorage.getItem("ts-theme");
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(saved || (prefersDark ? "dark" : "light"));
}

els.themeBtn.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(current === "dark" ? "light" : "dark");
});

/* -------------------------------------------------------------------------- */
/* Length selector                                                             */
/* -------------------------------------------------------------------------- */
els.lengthBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.lengthBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentLength = btn.dataset.length;
  });
});

/* -------------------------------------------------------------------------- */
/* Helpers                                                                     */
/* -------------------------------------------------------------------------- */
function updateCharCount() {
  els.charCount.textContent = els.input.value.length.toLocaleString();
}

function showError(message) {
  els.error.textContent = message;
  els.error.hidden = false;
}

function clearError() {
  els.error.hidden = true;
  els.error.textContent = "";
}

function showNote(message) {
  els.note.textContent = message;
  els.note.hidden = false;
}

function clearNote() {
  els.note.hidden = true;
  els.note.textContent = "";
}

function setLoading(isLoading) {
  els.summarizeBtn.disabled = isLoading;
  els.spinner.hidden = !isLoading;
  els.summarizeLabel.textContent = isLoading ? "Summarizing…" : "Summarize";
}

function setStatus(state, text) {
  els.statusDot.className = "dot " + state;
  els.statusText.textContent = text;
}

/* -------------------------------------------------------------------------- */
/* API calls                                                                   */
/* -------------------------------------------------------------------------- */
async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("health check failed");
    const data = await res.json();
    if (data.cuda_available) {
      els.cudaLabel.textContent = "CUDA Enabled";
      els.cudaSub.textContent = "GPU Acceleration";
    } else {
      els.cudaLabel.textContent = "CPU Mode";
      els.cudaSub.textContent = "No GPU detected";
    }
    if (data.model_loaded) {
      setStatus("ready", "Model Ready");
    } else {
      setStatus("busy", "Model loading…");
      setTimeout(checkHealth, 2500);
    }
  } catch (err) {
    setStatus("error", "Unavailable");
  }
}

async function summarize() {
  const text = els.input.value.trim();
  if (!text) {
    showError("Please enter some text to summarize.");
    return;
  }

  clearError();
  clearNote();
  setLoading(true);
  els.copyBtn.disabled = true;

  try {
    const res = await fetch("/api/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, length: currentLength }),
    });

    const data = await res.json().catch(() => ({}));

    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }

    lastSummary = data.summary || "";
    els.summaryText.textContent = lastSummary;
    els.summaryText.hidden = false;
    els.placeholder.hidden = true;

    els.copyBtn.disabled = !lastSummary;
    els.timeLabel.textContent = `${data.elapsed_seconds}s`;

    els.tokenMeta.hidden = false;
    els.tokenIn.textContent = data.input_tokens;
    els.tokenOut.textContent = data.output_tokens;
    const reduction = data.input_tokens > 0
      ? Math.round((1 - data.output_tokens / data.input_tokens) * 100)
      : 0;
    els.tokenReduction.textContent = `${reduction}%`;

    if (data.truncated) {
      showNote(
        "Note: the input exceeded the safety limit and was truncated. Split very large documents for best coverage."
      );
    } else if (data.num_chunks > 1) {
      showNote(
        `Whole-document summarisation: input split into ${data.num_chunks} chunks (${currentLength} length) so all parts are covered.`
      );
    }

    setStatus("ready", "Model Ready");
  } catch (err) {
    showError(err.message || "Something went wrong.");
  } finally {
    setLoading(false);
  }
}

async function copySummary() {
  if (!lastSummary) return;
  try {
    await navigator.clipboard.writeText(lastSummary);
    const original = els.copyBtn.innerHTML;
    els.copyBtn.innerHTML = "Copied!";
    setTimeout(() => (els.copyBtn.innerHTML = original), 1500);
  } catch (err) {
    showError("Could not copy to clipboard.");
  }
}

function clearAll() {
  els.input.value = "";
  updateCharCount();
  lastSummary = "";
  els.summaryText.textContent = "";
  els.summaryText.hidden = true;
  els.placeholder.hidden = false;
  els.copyBtn.disabled = true;
  els.timeLabel.textContent = "--s";
  els.tokenMeta.hidden = true;
  clearError();
  clearNote();
  els.input.focus();
}

els.input.addEventListener("input", updateCharCount);
els.summarizeBtn.addEventListener("click", summarize);
els.clearBtn.addEventListener("click", clearAll);
els.copyBtn.addEventListener("click", copySummary);

els.input.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    summarize();
  }
});

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  updateCharCount();
  checkHealth();
});
