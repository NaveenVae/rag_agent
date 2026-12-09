// DocChat frontend: vanilla JS, no build step.
const $ = (sel) => document.querySelector(sel);

const state = {
  history: [],          // [{role, content}] sent to the API for follow-up questions
  citations: new Map(), // message element -> Map(n -> citation)
  busy: false,
};

// ---------------------------------------------------------------- helpers

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

async function api(path, opts = {}) {
  const res = await fetch(`/api${path}`, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.status === 204 ? null : res.json();
}

function setStatus(text, isError = false) {
  const el = $("#upload-status");
  el.textContent = text;
  el.classList.toggle("error", isError);
}

// Minimal, XSS-safe markdown: input is escaped first, then a few patterns are formatted.
function renderMarkdown(src) {
  const lines = escapeHtml(src).split("\n");
  const inline = (s) =>
    s
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, "$1<em>$2</em>")
      .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (_, nums) =>
        nums.split(/\s*,\s*/).map((n) => `<button class="cite" data-n="${n}">${n}</button>`).join(""));

  let html = "";
  let i = 0;
  const collect = (re) => {
    const items = [];
    while (i < lines.length && re.test(lines[i])) items.push(lines[i++].replace(re, ""));
    return items;
  };
  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith("```")) {
      const code = [];
      i++;
      while (i < lines.length && !lines[i].startsWith("```")) code.push(lines[i++]);
      i++;
      html += `<pre><code>${code.join("\n")}</code></pre>`;
    } else if (/^#{1,4}\s/.test(line)) {
      const level = line.match(/^#+/)[0].length;
      html += `<h${level}>${inline(line.replace(/^#+\s/, ""))}</h${level}>`;
      i++;
    } else if (/^\s*[-*•]\s+/.test(line)) {
      html += `<ul>${collect(/^\s*[-*•]\s+/).map((t) => `<li>${inline(t)}</li>`).join("")}</ul>`;
    } else if (/^\s*\d+[.)]\s+/.test(line)) {
      html += `<ol>${collect(/^\s*\d+[.)]\s+/).map((t) => `<li>${inline(t)}</li>`).join("")}</ol>`;
    } else if (/^\|.*\|\s*$/.test(line)) {
      const rows = [];
      while (i < lines.length && /^\|.*\|\s*$/.test(lines[i])) rows.push(lines[i++]);
      const cells = (r) => r.trim().slice(1, -1).split("|").map((c) => inline(c.trim()));
      const body = rows.filter((r) => !/^\|[\s:|-]+\|$/.test(r.trim()));
      const [head, ...rest] = body;
      html += "<table><thead><tr>" + cells(head).map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>" +
        rest.map((r) => "<tr>" + cells(r).map((c) => `<td>${c}</td>`).join("") + "</tr>").join("") + "</tbody></table>";
    } else if (!line.trim()) {
      i++;
    } else {
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^(```|#{1,4}\s|\s*[-*•]\s+|\s*\d+[.)]\s+|\|)/.test(lines[i])) {
        para.push(lines[i++]);
      }
      html += `<p>${inline(para.join("<br>"))}</p>`;
    }
  }
  return html;
}

// ---------------------------------------------------------------- documents

async function loadDocuments() {
  const docs = await api("/documents");
  $("#doc-count").textContent = docs.length ? `(${docs.length})` : "";
  const list = $("#doc-list");
  list.innerHTML = docs.length ? "" : '<li class="muted">No documents yet</li>';
  for (const d of docs) {
    const li = document.createElement("li");
    const pages = d.num_pages ? `${d.num_pages} pages · ` : "";
    li.innerHTML = `
      <div class="name" title="${escapeHtml(d.source)}">${escapeHtml(d.doc_name)}
        <div class="meta">${pages}${d.num_chunks} chunks</div>
      </div>
      <button title="Delete">🗑</button>`;
    li.querySelector("button").onclick = async () => {
      if (!confirm(`Delete "${d.doc_name}"?`)) return;
      await api(`/documents/${d.doc_id}`, { method: "DELETE" });
      loadDocuments();
    };
    list.appendChild(li);
  }
}

async function uploadFiles(files) {
  if (!files.length) return;
  const form = new FormData();
  for (const f of files) form.append("files", f);
  setStatus(`Indexing ${files.length} file(s)…`);
  try {
    const res = await api("/documents", { method: "POST", body: form });
    setStatus(`Indexed ${res.map((d) => `${d.doc_name} (${d.num_chunks} chunks)`).join(", ")}`);
  } catch (e) {
    setStatus(e.message, true);
  }
  loadDocuments();
}

function setupUploads() {
  const dz = $("#dropzone");
  $("#file-input").onchange = (e) => { uploadFiles([...e.target.files]); e.target.value = ""; };
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("drag"); };
  dz.ondragleave = () => dz.classList.remove("drag");
  dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove("drag"); uploadFiles([...e.dataTransfer.files]); };

  $("#url-form").onsubmit = async (e) => {
    e.preventDefault();
    const url = $("#url-input").value.trim();
    setStatus(`Fetching ${url}…`);
    try {
      const d = await api("/documents/url", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }),
      });
      setStatus(`Indexed ${d.doc_name} (${d.num_chunks} chunks)`);
      $("#url-input").value = "";
    } catch (err) {
      setStatus(err.message, true);
    }
    loadDocuments();
  };
}

// ---------------------------------------------------------------- chat

function addMessage(role) {
  $("#empty")?.remove();
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.innerHTML = role === "assistant"
    ? `<details class="steps hidden"><summary></summary><ol></ol></details><div class="bubble"></div><div class="sources"></div>`
    : `<div class="bubble"></div>`;
  $("#messages").appendChild(el);
  return el;
}

function scrollToBottom() {
  const m = $("#messages");
  m.scrollTop = m.scrollHeight;
}

function describeCall(name, args) {
  if (name === "search_documents") {
    const scope = args.doc_ids?.length ? ` in ${args.doc_ids.length} doc(s)` : "";
    return `<code>search</code> “${escapeHtml(args.query || "")}”${scope}`;
  }
  if (name === "summarize_document") return `<code>summarize</code> ${escapeHtml(args.doc_id || "")}${args.focus ? ` (focus: ${escapeHtml(args.focus)})` : ""}`;
  if (name === "list_documents") return `<code>list documents</code>`;
  return `<code>${escapeHtml(name)}</code>`;
}

async function* readSSE(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const data = raw.split("\n").filter((l) => l.startsWith("data: ")).map((l) => l.slice(6)).join("\n");
      if (data) yield JSON.parse(data);
    }
  }
}

async function ask(question) {
  if (state.busy || !question.trim()) return;
  state.busy = true;
  $("#send-btn").disabled = true;

  const userEl = addMessage("user");
  userEl.querySelector(".bubble").textContent = question;
  const el = addMessage("assistant");
  const bubble = el.querySelector(".bubble");
  const steps = el.querySelector(".steps");
  const stepList = steps.querySelector("ol");
  const engineSel = $("#engine");
  bubble.classList.add("cursor");

  let answer = "";
  let toolCalls = 0;
  const started = performance.now();
  const summary = (text) => (steps.querySelector("summary").innerHTML = text);

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: state.history, engine: engineSel.value }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);

    for await (const ev of readSSE(res)) {
      if (ev.type === "token") {
        answer += ev.text;
        bubble.innerHTML = renderMarkdown(answer);
      } else if (ev.type === "tool_call") {
        toolCalls++;
        steps.classList.remove("hidden");
        const li = document.createElement("li");
        li.innerHTML = describeCall(ev.name, ev.args || {}) + ' <span class="result">…</span>';
        stepList.appendChild(li);
        summary(`⚙ Working… (${toolCalls} tool call${toolCalls > 1 ? "s" : ""})`);
      } else if (ev.type === "tool_result") {
        const pending = [...stepList.querySelectorAll(".result")].find((r) => r.textContent === "…");
        if (pending) pending.textContent = `→ ${ev.summary}`;
      } else if (ev.type === "citations") {
        renderSources(el, ev.citations);
      } else if (ev.type === "error") {
        bubble.innerHTML += `<p class="error">⚠ ${escapeHtml(ev.message)}</p>`;
      }
      scrollToBottom();
    }
  } catch (e) {
    bubble.innerHTML += `<p class="error">⚠ ${escapeHtml(e.message)}</p>`;
  } finally {
    bubble.classList.remove("cursor");
    const secs = ((performance.now() - started) / 1000).toFixed(1);
    summary(`⚙ ${toolCalls} tool call${toolCalls === 1 ? "" : "s"} · ${secs}s`);
    const tag = document.createElement("div");
    tag.className = "engine-tag";
    tag.textContent = engineSel.options[engineSel.selectedIndex].text;
    el.appendChild(tag);
    if (answer) {
      state.history.push({ role: "user", content: question }, { role: "assistant", content: answer });
    }
    state.busy = false;
    $("#send-btn").disabled = false;
    scrollToBottom();
  }
}

function renderSources(el, citations) {
  const map = new Map(citations.map((c) => [String(c.n), c]));
  state.citations.set(el, map);
  const box = el.querySelector(".sources");
  box.innerHTML = "";
  for (const c of citations) {
    const chip = document.createElement("button");
    chip.className = "source-chip";
    chip.dataset.n = c.n;
    chip.innerHTML = `<b>${c.n}</b>${escapeHtml(c.doc_name)}${c.page ? ` · p.${c.page}` : ""}`;
    box.appendChild(chip);
  }
}

function showSource(c) {
  $("#source-title").textContent = `[${c.n}] ${c.doc_name}`;
  $("#source-meta").textContent = c.page ? `Page ${c.page}` : "";
  $("#source-text").textContent = c.text;
  $("#source-panel").classList.remove("hidden");
}

function setupChat() {
  const input = $("#question");
  $("#chat-form").onsubmit = (e) => {
    e.preventDefault();
    const q = input.value;
    input.value = "";
    input.style.height = "auto";
    ask(q);
  };
  input.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chat-form").requestSubmit(); }
  };
  input.oninput = () => { input.style.height = "auto"; input.style.height = `${input.scrollHeight}px`; };

  document.querySelectorAll(".suggestions button").forEach((b) => (b.onclick = () => ask(b.textContent)));

  // Citation clicks (inline [n] buttons and source chips) via event delegation.
  $("#messages").addEventListener("click", (e) => {
    const btn = e.target.closest(".cite, .source-chip");
    if (!btn) return;
    const c = state.citations.get(btn.closest(".msg"))?.get(btn.dataset.n);
    if (c) showSource(c);
  });
  $("#source-close").onclick = () => $("#source-panel").classList.add("hidden");
  $("#clear-btn").onclick = () => location.reload();
}

async function loadHealth() {
  const h = await api("/health");
  const sel = $("#engine");
  sel.innerHTML = Object.entries(h.engines).map(([k, v]) => `<option value="${k}">${escapeHtml(v)}</option>`).join("");
  const saved = localStorage.getItem("engine");
  if (saved && h.engines[saved]) sel.value = saved;
  sel.onchange = () => localStorage.setItem("engine", sel.value);
  $("#health").innerHTML = h.openai_configured
    ? `Model: ${escapeHtml(h.chat_model)}<br>Embeddings: ${escapeHtml(h.embedding_model)}`
    : `<span class="warn">OPENAI_API_KEY is not set. Add it to .env and restart.</span>`;
}

setupUploads();
setupChat();
loadHealth();
loadDocuments();
