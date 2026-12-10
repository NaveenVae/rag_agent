// DocChat frontend: vanilla JS, no build step.
const $ = (sel) => document.querySelector(sel);

const state = {
  history: [],          // [{role, content}] sent to the API for follow-up questions
  citations: new Map(), // message element -> Map(n -> citation)
  artifacts: new Map(), // message element -> [{title, code, complete, truncated}]
  open: null,           // artifact shown in the panel: {el, i, loaded}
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

// ---------------------------------------------------------------- artifacts

// The model wraps self-contained HTML in <artifact title="…">…</artifact>.
// The last one may still be streaming, so a missing closing tag matches end of input.
const ARTIFACT_RE = /<artifact\b([^>]*)>([\s\S]*?)(<\/artifact>|$)/gi;

// Artifacts run in a sandboxed iframe with no network access, so content from
// untrusted documents can't make them exfiltrate data.
const ARTIFACT_CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; " +
  "img-src data: blob:; font-src data:; media-src data: blob:";

function parseAnswer(src, streaming) {
  const segments = [];
  const artifacts = [];
  let last = 0;
  for (const m of src.matchAll(ARTIFACT_RE)) {
    segments.push({ text: src.slice(last, m.index) });
    const title = m[1].match(/title\s*=\s*"([^"]*)"/i)?.[1] || "Artifact";
    const code = m[2].trim().replace(/^```[\w-]*\n?/, "").replace(/\n?```$/, "");
    const closed = Boolean(m[3]);
    artifacts.push({ title, code, complete: closed || !streaming, truncated: !closed && !streaming });
    segments.push({ artifact: artifacts.length - 1 });
    last = m.index + m[0].length;
  }
  segments.push({ text: src.slice(last) });

  // Drop stray code fences the model may put around an artifact.
  segments.forEach((s, k) => {
    if (!("text" in s)) return;
    if (segments[k + 1]?.artifact !== undefined) s.text = s.text.replace(/```[\w-]*\s*$/, "");
    if (segments[k - 1]?.artifact !== undefined) s.text = s.text.replace(/^\s*```/, "");
  });
  // Hide a half-streamed opening tag such as "<artif" until it completes.
  const tail = segments[segments.length - 1];
  if (streaming) tail.text = tail.text.replace(/<(?:a(?:r(?:t(?:i(?:f(?:a(?:c(?:t\b[^>]*)?)?)?)?)?)?)?)?$/i, "");
  return { segments, artifacts };
}

function artifactCard(a, i) {
  const lines = a.code ? a.code.split("\n").length : 0;
  const meta = !a.complete ? `Writing… ${lines} lines`
    : a.truncated ? `Truncated · ${lines} lines · click to open`
    : `Interactive HTML · ${lines} lines · click to open`;
  return `<button class="artifact-card${a.complete ? "" : " pending"}" data-i="${i}">
    <span class="icon">◧</span>
    <span><span class="title">${escapeHtml(a.title)}</span><span class="meta">${meta}</span></span>
  </button>`;
}

function renderAnswer(el, answer, streaming) {
  const { segments, artifacts } = parseAnswer(answer, streaming);
  state.artifacts.set(el, artifacts);
  el.querySelector(".bubble").innerHTML = segments
    .map((s) => ("text" in s ? renderMarkdown(s.text) : artifactCard(artifacts[s.artifact], s.artifact)))
    .join("");
  return artifacts;
}

function buildSrcdoc(code) {
  const meta = `<meta http-equiv="Content-Security-Policy" content="${ARTIFACT_CSP}">`;
  if (/<head[^>]*>/i.test(code)) return code.replace(/<head[^>]*>/i, (m) => m + meta);
  if (/<html[^>]*>/i.test(code)) return code.replace(/<html[^>]*>/i, (m) => `${m}<head>${meta}</head>`);
  return `<!doctype html><html><head><meta charset="utf-8">${meta}</head><body>${code}</body></html>`;
}

function setArtifactTab(tab) {
  $("#tab-preview").classList.toggle("active", tab === "preview");
  $("#tab-code").classList.toggle("active", tab === "code");
  $("#artifact-frame").classList.toggle("hidden", tab !== "preview");
  $("#artifact-code").classList.toggle("hidden", tab !== "code");
}

function currentArtifact() {
  const o = state.open;
  return o && state.artifacts.get(o.el)?.[o.i];
}

// Bring the panel up to date: stream code while the artifact is being written,
// then load the preview once it is complete.
function syncArtifactPanel() {
  const a = currentArtifact();
  if (!a) return;
  $("#artifact-title").textContent = a.title;
  const codeEl = $("#artifact-code");
  if (codeEl.textContent !== a.code) {
    codeEl.textContent = a.code;
    if (!a.complete) codeEl.scrollTop = codeEl.scrollHeight;
  }
  if (a.complete && state.open.loaded !== a.code) {
    $("#artifact-frame").srcdoc = buildSrcdoc(a.code);
    state.open.loaded = a.code;
    setArtifactTab("preview");
  }
}

function openArtifact(el, i) {
  if (!state.artifacts.get(el)?.[i]) return;
  state.open = { el, i, loaded: null };
  $("#source-panel").classList.add("hidden");
  $("#artifact-panel").classList.remove("hidden");
  $("#artifact-frame").srcdoc = "";
  setArtifactTab("code");
  syncArtifactPanel();
}

function setupArtifacts() {
  $("#tab-preview").onclick = () => setArtifactTab("preview");
  $("#tab-code").onclick = () => setArtifactTab("code");
  $("#artifact-close").onclick = () => {
    $("#artifact-panel").classList.add("hidden");
    state.open = null;
  };
  $("#artifact-reload").onclick = () => {
    if (!state.open) return;
    state.open.loaded = null;
    syncArtifactPanel();
  };
  $("#artifact-copy").onclick = async (e) => {
    const a = currentArtifact();
    if (!a) return;
    await navigator.clipboard.writeText(a.code);
    e.target.textContent = "Copied";
    setTimeout(() => (e.target.textContent = "Copy"), 1200);
  };
  $("#artifact-download").onclick = () => {
    const a = currentArtifact();
    if (!a) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([buildSrcdoc(a.code)], { type: "text/html" }));
    link.download = `${a.title.replace(/[^\w-]+/g, "_").replace(/^_|_$/g, "") || "artifact"}.html`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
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
  let artifactsSeen = 0;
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
        const artifacts = renderAnswer(el, answer, true);
        if (artifacts.length > artifactsSeen) {
          artifactsSeen = artifacts.length;
          openArtifact(el, artifacts.length - 1); // auto-open new artifacts, like Claude
        } else if (state.open?.el === el) {
          syncArtifactPanel();
        }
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
    if (answer) {
      const errors = [...bubble.querySelectorAll(".error")].map((e) => e.outerHTML).join("");
      renderAnswer(el, answer, false); // final pass: settles any artifact left unclosed
      bubble.insertAdjacentHTML("beforeend", errors);
      if (state.open?.el === el) syncArtifactPanel();
    }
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
  $("#artifact-panel").classList.add("hidden");
  state.open = null;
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
    const card = e.target.closest(".artifact-card");
    if (card) return openArtifact(card.closest(".msg"), Number(card.dataset.i));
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
setupArtifacts();
loadHealth();
loadDocuments();
