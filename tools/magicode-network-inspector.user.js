// ==UserScript==
// @name         Magicode Upload Network Inspector
// @namespace    https://github.com/unisocsu/kaggle-music-generator
// @version      1.1.0
// @description  Inspect Magicode upload request metadata and response URLs without recording file contents or credentials.
// @match        https://send.magicode.me/*
// @run-at       document-start
// @grant        GM_setClipboard
// ==/UserScript==

(() => {
  "use strict";

  const STORAGE_KEY = "magicode-network-inspector-v2";
  let entries = [];
  try { entries = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || "[]"); } catch { entries = []; }
  let enabled = true;
  let panel;
  let output;

  const MAX_RESPONSE_CHARS = 4000;

  function safeUrl(value) {
    try {
      const u = new URL(value, location.href);
      // Query parameters can contain temporary tokens; keep names but redact values.
      for (const key of [...u.searchParams.keys()]) u.searchParams.set(key, "[redacted]");
      return u.href;
    } catch {
      return String(value || "");
    }
  }

  function safeText(value) {
    return String(value ?? "")
      .replace(/"(keyUpload|keyFile|authorization|token|secret|password|api[_-]?key)"\s*:\s*"[^"]*"/ig, '"$1":"[redacted]"')
      .replace(/(authorization\s*[:=]\s*)([^\s,;]+)/ig, "$1[redacted]")
      .replace(/(keyUpload|keyFile|token|secret|password|api[_-]?key)(\s*[:=]\s*)([^\s&,;]+)/ig, "$1$2[redacted]")
      .slice(0, MAX_RESPONSE_CHARS);
  }

  function describeBody(body) {
    if (body == null) return null;
    if (body instanceof FormData) {
      return [...body.entries()].map(([name, value]) => {
        if (value instanceof File) {
          return { name, type: "file", filename: value.name, mimeType: value.type, size: value.size };
        }
        return { name, type: "text", value: safeText(value).slice(0, 300) };
      });
    }
    if (body instanceof URLSearchParams) return { type: "URLSearchParams", value: safeText(body.toString()).slice(0, 1000) };
    if (typeof body === "string") return { type: "string", value: safeText(body).slice(0, 1000) };
    if (body instanceof Blob) return { type: "Blob", mimeType: body.type, size: body.size };
    return { type: Object.prototype.toString.call(body) };
  }

  function add(entry) {
    if (!enabled) return;
    entries.push({ time: new Date().toISOString(), ...entry });
    if (entries.length > 200) entries.shift();
    try { sessionStorage.setItem(STORAGE_KEY, JSON.stringify(entries)); } catch {}
    render();
  }

  function render() {
    if (!output) return;
    output.textContent = entries.slice(-30).map((e, i) => {
      const n = Math.max(0, entries.length - Math.min(entries.length, 30)) + i + 1;
      return `#${n} ${e.kind} ${e.method || ""} ${e.url || ""}\n${JSON.stringify(e.details || {}, null, 2)}`;
    }).join("\n\n--------------------\n\n") || "ממתין לבקשות רשת…";
    output.scrollTop = output.scrollHeight;
  }

  function ensurePanel() {
    if (panel || !document.documentElement) return;
    panel = document.createElement("div");
    panel.id = "magicode-network-inspector";
    panel.style.cssText = "position:fixed;z-index:2147483647;bottom:12px;right:12px;width:min(680px,calc(100vw - 24px));max-height:65vh;background:#111827;color:#f9fafb;border:1px solid #64748b;border-radius:10px;box-shadow:0 8px 30px #0008;font:13px/1.4 monospace;direction:ltr;display:flex;flex-direction:column;overflow:hidden";
    const bar = document.createElement("div");
    bar.style.cssText = "display:flex;gap:6px;align-items:center;padding:8px;background:#1f2937;flex-wrap:wrap";
    const title = document.createElement("strong");
    title.textContent = "Magicode Network Inspector";
    title.style.marginRight = "auto";
    bar.append(title);
    const makeButton = (label, action) => {
      const b = document.createElement("button");
      b.textContent = label;
      b.style.cssText = "cursor:pointer;padding:5px 8px;border:0;border-radius:5px;background:#374151;color:white";
      b.addEventListener("click", action);
      bar.append(b);
    };
    makeButton("Pause", () => { enabled = !enabled; });
    makeButton("Copy", () => {
      const text = JSON.stringify(entries, null, 2);
      if (typeof GM_setClipboard === "function") GM_setClipboard(text);
      else navigator.clipboard?.writeText(text);
    });
    makeButton("Clear", () => { entries.length = 0; try { sessionStorage.removeItem(STORAGE_KEY); } catch {} render(); });
    makeButton("Hide", () => { panel.remove(); panel = null; output = null; });
    output = document.createElement("pre");
    output.style.cssText = "margin:0;padding:10px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;max-height:55vh";
    panel.append(bar, output);
    document.documentElement.append(panel);
    render();
  }

  const panelTimer = setInterval(() => {
    if (document.documentElement) {
      ensurePanel();
      clearInterval(panelTimer);
    }
  }, 50);

  // Fetch: record request metadata and a bounded, redacted text response preview.
  const originalFetch = window.fetch;
  window.fetch = async function(input, init = {}) {
    const url = typeof input === "string" || input instanceof URL ? String(input) : input.url;
    const method = (init.method || (input && input.method) || "GET").toUpperCase();
    const body = init.body;
    const started = performance.now();
    add({ kind: "fetch-request", method, url: safeUrl(url), details: { body: describeBody(body) } });
    try {
      const response = await originalFetch.apply(this, arguments);
      const record = { kind: "fetch-response", method, url: safeUrl(response.url || url), details: { status: response.status, ok: response.ok, durationMs: Math.round(performance.now() - started) } };
      try {
        const clone = response.clone();
        const type = clone.headers.get("content-type") || "";
        if (/json|text|xml|javascript/i.test(type)) record.details.responsePreview = safeText(await clone.text());
      } catch (e) {
        record.details.previewError = String(e);
      }
      add(record);
      return response;
    } catch (error) {
      add({ kind: "fetch-error", method, url: safeUrl(url), details: { error: safeText(error) } });
      throw error;
    }
  };

  // XMLHttpRequest: common upload path for older jQuery-based pages.
  const xhrMeta = new WeakMap();
  const originalOpen = XMLHttpRequest.prototype.open;
  const originalSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function(method, url) {
    xhrMeta.set(this, { method: String(method || "GET").toUpperCase(), url: safeUrl(url), started: 0 });
    return originalOpen.apply(this, arguments);
  };
  XMLHttpRequest.prototype.send = function(body) {
    const meta = xhrMeta.get(this) || { method: "GET", url: "" };
    meta.started = performance.now();
    add({ kind: "xhr-request", method: meta.method, url: meta.url, details: { body: describeBody(body) } });
    this.addEventListener("loadend", () => {
      const details = { status: this.status, statusText: this.statusText, durationMs: Math.round(performance.now() - meta.started) };
      try {
        const type = this.getResponseHeader("content-type") || "";
        if (/json|text|xml|javascript/i.test(type)) {
          const value = typeof this.responseText === "string" ? this.responseText : "";
          details.responsePreview = safeText(value);
        }
      } catch (e) {
        details.previewError = String(e);
      }
      add({ kind: "xhr-response", method: meta.method, url: safeUrl(this.responseURL || meta.url), details });
    }, { once: true });
    return originalSend.apply(this, arguments);
  };


  // Capture navigation and page changes: the upload result may be rendered after a reload.
  function recordPageState(reason) {
    const links = [...document.querySelectorAll("a[href]")].map(a => ({
      text: (a.innerText || a.textContent || "").trim().slice(0, 160),
      href: safeUrl(a.href)
    })).filter(a => a.href && !a.href.startsWith("javascript:")).slice(0, 40);
    add({ kind: "page-state", url: safeUrl(location.href), details: {
      reason,
      title: document.title,
      links,
      visibleText: (document.body?.innerText || "").trim().slice(0, 1200)
    }});
  }

  const originalPushState = history.pushState;
  history.pushState = function() {
    const result = originalPushState.apply(this, arguments);
    recordPageState("history.pushState");
    return result;
  };
  const originalReplaceState = history.replaceState;
  history.replaceState = function() {
    const result = originalReplaceState.apply(this, arguments);
    recordPageState("history.replaceState");
    return result;
  };
  window.addEventListener("popstate", () => recordPageState("popstate"));
  window.addEventListener("hashchange", () => recordPageState("hashchange"));
  document.addEventListener("click", event => {
    const a = event.target?.closest?.("a[href]");
    if (a) add({ kind: "navigation-click", method: "GET", url: safeUrl(a.href), details: { text: (a.innerText || a.textContent || "").trim().slice(0, 200) } });
  }, true);
  document.addEventListener("submit", event => {
    const form = event.target;
    add({ kind: "form-submit", method: (form.method || "GET").toUpperCase(), url: safeUrl(form.action || location.href), details: { fields: [...new FormData(form).keys()] } });
  }, true);
  window.addEventListener("beforeunload", () => {
    add({ kind: "page-unload", url: safeUrl(location.href), details: { destination: "document navigation or reload" } });
  });
  window.addEventListener("DOMContentLoaded", () => recordPageState("DOMContentLoaded"), { once: true });
  window.addEventListener("load", () => recordPageState("load"), { once: true });
  let lastPageSignature = "";
  const pageObserver = new MutationObserver(() => {
    const bodyText = (document.body?.innerText || "").trim().slice(0, 1200);
    const linkText = [...(document.querySelectorAll("a[href]"))].map(a => a.href + "|" + (a.innerText || a.textContent || "")).join("\\n").slice(0, 3000);
    const signature = location.href + "|" + bodyText + "|" + linkText;
    if (signature !== lastPageSignature) {
      lastPageSignature = signature;
      recordPageState("DOM updated");
    }
  });
  const observerStart = setInterval(() => {
    if (document.body) {
      pageObserver.observe(document.body, { childList: true, subtree: true });
      clearInterval(observerStart);
    }
  }, 100);

  // sendBeacon metadata only; the browser does not expose its response.
  if (navigator.sendBeacon) {
    const originalBeacon = navigator.sendBeacon.bind(navigator);
    navigator.sendBeacon = function(url, data) {
      add({ kind: "beacon", method: "POST", url: safeUrl(url), details: { body: describeBody(data) } });
      return originalBeacon(url, data);
    };
  }
})();
