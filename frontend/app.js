/* PulseQueue frontend — vanilla JS, no build step.
   All dynamic text is inserted with textContent / DOM nodes (never innerHTML).
   The board is a read-only view of server state; every mutation goes through the API. */
(() => {
  "use strict";

  // ------------------------------------------------------------------ helpers
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = String(v);
        else if (k === "dataset") Object.assign(node.dataset, v);
        else if (k === "checked" || k === "disabled" || k === "selected") node[k] = Boolean(v);
        else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
        else if (v === true) node.setAttribute(k, "");
        else node.setAttribute(k, String(v));
      }
    }
    for (const c of children.flat(Infinity)) {
      if (c === null || c === undefined || c === false) continue;
      node.append(c.nodeType ? c : document.createTextNode(String(c)));
    }
    return node;
  }

  function clear(node) { while (node && node.firstChild) node.removeChild(node.firstChild); }
  function tag(text, cls) { return h("span", { class: `tag ${cls || "tag-gray"}`, text }); }
  function chip(...parts) {
    const c = document.createElement("span");
    c.className = "chip";
    for (const p of parts.flat()) {
      if (p === null || p === undefined || p === false) continue;
      if (p && p.nodeType) c.append(p);
      else c.append(document.createTextNode(String(p)));
    }
    return c;
  }
  function strong(text) { return h("b", { text }); }
  function pad2(n) { return String(n).padStart(2, "0"); }

  function parseDate(iso) { const d = iso ? new Date(iso) : null; return d && !Number.isNaN(d.getTime()) ? d : null; }
  function fmtTime(iso) {
    const d = parseDate(iso);
    if (!d) return "—";
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }
  function fmtDateTime(iso) {
    const d = parseDate(iso);
    if (!d) return "—";
    return d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }
  function timeAgo(iso) {
    const d = parseDate(iso);
    if (!d) return "";
    const s = Math.max(0, Math.floor((Date.now() - d.getTime()) / 1000));
    if (s < 5) return "just now";
    if (s < 60) return `${s}s ago`;
    const m = Math.floor(s / 60);
    if (m < 60) return `${m}m ago`;
    const hrs = Math.floor(m / 60);
    if (hrs < 24) return `${hrs}h ago`;
    return `${Math.floor(hrs / 24)}d ago`;
  }
  const fmtPct = (x) => (typeof x === "number" && Number.isFinite(x) ? `${Math.round(x * 1000) / 10}%` : "—");
  const fmtNum = (x, digits = 2) => (typeof x === "number" && Number.isFinite(x) ? x.toFixed(digits) : "—");
  const safeFile = (s) => String(s || "").replace(/[^a-zA-Z0-9_-]/g, "_");

  // ------------------------------------------------------------------ domain metadata
  const PRIORITY = {
    1: { short: "P1", label: "Immediate" },
    2: { short: "P2", label: "Emergent" },
    3: { short: "P3", label: "Urgent" },
    4: { short: "P4", label: "Standard" },
    5: { short: "P5", label: "Low priority" },
  };
  const pClass = (n) => `p${Number(n) || 5}`;
  const pLabel = (n, short = false) => {
    const p = PRIORITY[Number(n)];
    if (!p) return "—";
    return short ? `${p.short} ${p.label}` : p.label;
  };

  // Queue filters — each stat card is a predicate over a queue item.
  const QUEUE_FILTERS = {
    all: { label: "all patients", note: "all patients", test: () => true },
    1: { label: "P1 Immediate", note: "P1 Immediate only", test: (it) => Number(it.effective_urgency) === 1 },
    2: { label: "P2 Emergent", note: "P2 Emergent only", test: (it) => Number(it.effective_urgency) === 2 },
    3: { label: "P3 Urgent", note: "P3 Urgent only", test: (it) => Number(it.effective_urgency) === 3 },
    4: { label: "P4 Standard", note: "P4 Standard only", test: (it) => Number(it.effective_urgency) === 4 },
    5: { label: "P5 Low", note: "P5 Low priority only", test: (it) => Number(it.effective_urgency) === 5 },
    override: { label: "staff overrides", note: "active staff overrides only", test: (it) => Boolean(it.override_active) },
    deteriorating: { label: "worsening trend", note: "patients with a worsening trend only", test: (it) => Boolean(it.deteriorating) },
    missing_core: { label: "missing core vitals", note: "patients missing core vitals only", test: (it) => Number(it.missing_core_count) > 0 },
  };
  const queueFilter = (f) => QUEUE_FILTERS[f] || QUEUE_FILTERS.all;

  const LANG_LABEL = { en: "English", auto: "Auto" };
  const LANG_SHORT = { en: "EN", auto: "AUTO" };

  const SOURCE_LABEL = {
    gemini: "Gemini refined",
    template_local: "Deterministic template",
    template_only_simulated: "Simulated · template only",
    template_fallback: "Fallback template (Gemini error)",
    template_guardrail_fallback: "Fallback template (guardrail rejected)",
    template_guardrail: "Fallback template (guardrail)",
  };
  const sourceLabel = (s) => SOURCE_LABEL[s] || (s ? String(s).replace(/_/g, " ") : "unknown");
  function sourceTag(source) {
    if (source === "gemini") return tag(sourceLabel(source), "tag-green");
    if (source === "template_guardrail_fallback" || source === "template_guardrail") return tag(sourceLabel(source), "tag-amber");
    if (source === "template_fallback") return tag(sourceLabel(source), "tag-amber");
    if (source === "template_only_simulated") return tag(sourceLabel(source), "tag-sim");
    return tag(sourceLabel(source), "tag-gray");
  }

  const RULE_LABEL = {
    red_flag_single: "Red flag",
    red_flag_multiple: "Multiple red flags",
    red_flag_plus_critical_vital: "Red flag + critical vital",
    critical_vital: "Critical vital",
    multiple_critical_vitals: "Multiple critical vitals",
    news2_critical: "NEWS2 critical (≥9)",
    news2_high: "NEWS2 high (≥7)",
    qsofa_positive: "qSOFA positive (≥2)",
    missing_core_vitals: "Missing core vitals",
    missing_key_vital: "SpO₂ or RR missing",
    trend_escalation: "Worsening trend",
  };
  const ruleLabel = (r) => RULE_LABEL[r] || String(r || "").replace(/_/g, " ");

  const DEGRADED_LABEL = {
    gemini_unavailable: "Gemini unavailable — local fallback used",
    demo_outage: "Simulated Gemini outage",
    llm_output_rejected_by_guardrail: "LLM draft rejected by guardrail",
    dense_embeddings_fallback: "Dense embeddings unavailable — BM25 + TF-IDF used",
  };
  const degradedLabel = (r) => DEGRADED_LABEL[r] || String(r || "").replace(/_/g, " ");
  const QUALITY_LABEL = {
    red_flag_sets_differ: "Gemini and local NLP red flags differed — union used",
    deterioration_trend_detected: "Worsening trend detected vs previous reading",
  };
  const qualityLabel = (f) => QUALITY_LABEL[f] || String(f || "").replace(/_/g, " ");

  const NEWS_LABEL = { rr: "Resp", spo2: "SpO₂", on_oxygen: "Oxygen", sbp: "SBP", hr: "HR", consciousness: "AVPU", temp_c: "Temp" };
  const QSOFA_LABEL = { rr: "Resp ≥22", sbp: "SBP ≤100", consciousness: "Altered mentation" };
  const CONSC = { alert: "Alert", voice: "Responds to voice", pain: "Responds to pain", unresponsive: "Unresponsive" };

  const VITAL_SPECS = [
    { key: "hr", label: "Heart rate", unit: "bpm", fmt: (v) => `${v} bpm`, cls: (v) => (v <= 40 || v >= 131 ? "crit" : v < 50 || v > 110 ? "warn" : "") },
    { key: "rr", label: "Respiratory rate", unit: "/min", fmt: (v) => `${v} /min`, cls: (v) => (v <= 8 || v >= 25 ? "crit" : v < 12 || v >= 21 ? "warn" : "") },
    { key: "spo2", label: "SpO₂", unit: "%", fmt: (v) => `${v}%`, cls: (v) => (v <= 91 ? "crit" : v <= 95 ? "warn" : "") },
    { key: "sbp", label: "Systolic BP", unit: "mmHg", fmt: (v) => `${v} mmHg`, cls: (v) => (v <= 90 ? "crit" : v <= 100 || v >= 180 ? "warn" : "") },
    { key: "dbp", label: "Diastolic BP", unit: "mmHg", fmt: (v) => `${v} mmHg`, cls: (v) => (v >= 120 || v < 40 ? "crit" : v >= 100 ? "warn" : "") },
    { key: "temp_c", label: "Temperature", unit: "°C", fmt: (v) => `${v} °C`, cls: (v) => (v <= 35 || v >= 39.5 ? "crit" : v >= 38 || v < 36 ? "warn" : "") },
    { key: "consciousness", label: "Consciousness (AVPU)", unit: "", fmt: (v) => CONSC[v] || String(v), cls: (v) => (v === "unresponsive" || v === "pain" ? "crit" : v === "voice" ? "warn" : "") },
    { key: "on_oxygen", label: "On supplemental oxygen", unit: "", fmt: (v) => (v === true ? "Yes" : v === false ? "No (room air)" : String(v)), cls: () => "" },
  ];

  // ------------------------------------------------------------------ state
  const state = {
    snapshot: null,
    filter: "all",
    ws: null,
    wsConnected: false,
    wsRetry: 0,
    reconnectTimer: null,
    pingTimer: null,
    seedingTimer: null,
    selectedPatientId: null,
    detail: null,
    detailLoading: false,
    readingPatientId: null,
    overridePatientId: null,
    surgeBusy: false,
    bannerTimer: null,
    alertSeq: 0,
    audit: null,
    auditFilter: "",
    brief: null,
  };

  // ------------------------------------------------------------------ API
  async function api(method, url, body) {
    const opts = { method, headers: { Accept: "application/json" } };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    let res;
    try {
      res = await fetch(url, opts);
    } catch (err) {
      return { ok: false, status: 0, data: { code: "network_error", message: "Cannot reach the server. Check your connection and try again.", errors: [] } };
    }
    let data = null;
    try { data = await res.json(); } catch { data = null; }
    if (!res.ok) {
      let detail = data && data.detail ? data.detail : null;
      if (typeof detail === "string") detail = { code: "error", message: detail, errors: [] };
      if (!detail) detail = { code: "error", message: `Request failed (HTTP ${res.status}). Nothing was silently applied.`, errors: [] };
      if (!Array.isArray(detail.errors)) detail.errors = [];
      return { ok: false, status: res.status, data: detail };
    }
    return { ok: true, status: res.status, data };
  }
  const fetchSnapshot = async () => api("GET", "/api/queue");
  async function refreshSnapshot() {
    const res = await fetchSnapshot();
    if (res.ok) applySnapshot(res.data);
    return res;
  }

  // ------------------------------------------------------------------ toasts + banners
  function showToast(title, message, kind = "info", timeout = 5200) {
    const root = $("#toast-root");
    if (!root) return;
    const toast = h("div", { class: `toast ${kind}`, role: kind === "error" ? "alert" : "status" },
      h("div", { style: "min-width:0;flex:1" },
        h("div", { class: "toast-title", text: title }),
        message ? h("div", { class: "toast-msg", text: message }) : null,
      ),
      h("button", { class: "toast-close", type: "button", "aria-label": "Dismiss notification", text: "✕", onClick: () => toast.remove() }),
    );
    root.append(toast);
    while (root.children.length > 4) root.firstElementChild.remove();
    if (timeout > 0) setTimeout(() => { if (toast.isConnected) toast.remove(); }, timeout);
  }

  function showAlertBanner(alert) {
    if (!alert) return;
    const banner = $("#alert-banner");
    if (!banner) return;
    const sev = alert.severity || "warning";
    banner.className = "banner banner-alert" + (sev === "info" ? " info" : "");
    banner.dataset.patient = alert.patient_id || "";
    clear(banner);
    banner.append(
      h("strong", { text: sev === "critical" ? "⚠ DETERIORATION:" : sev === "warning" ? "⚠ CHANGE ALERT:" : "ℹ UPDATE:" }),
      h("span", { text: `${alert.title || ""}${alert.message ? " — " + alert.message : ""}` }),
      h("span", { class: "small", style: "opacity:.85;font-weight:500", text: "click to open · dismisses in a few seconds" }),
    );
    banner.classList.remove("hidden");
    clearTimeout(state.bannerTimer);
    state.bannerTimer = setTimeout(() => banner.classList.add("hidden"), sev === "critical" ? 10000 : 8000);
  }
  function hideAlertBanner() {
    const b = $("#alert-banner");
    if (b) b.classList.add("hidden");
    clearTimeout(state.bannerTimer);
  }

  // ------------------------------------------------------------------ WebSocket
  function setWsPill(status) {
    const dot = $("#ws-dot");
    const text = $("#ws-text");
    if (!dot || !text) return;
    dot.className = "dot " + (status === "connected" ? "dot-green" : status === "connecting" ? "dot-amber" : "dot-red");
    text.textContent = status === "connected" ? "Live" : status === "connecting" ? "Connecting…" : "Reconnecting…";
  }

  function connectWS() {
    if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) return;
    setWsPill("connecting");
    let ws;
    try {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws`);
    } catch (err) {
      setWsPill("offline");
      scheduleReconnect();
      return;
    }
    state.ws = ws;
    ws.onopen = () => {
      state.wsConnected = true;
      state.wsRetry = 0;
      setWsPill("connected");
      clearInterval(state.pingTimer);
      state.pingTimer = setInterval(() => {
        if (state.ws && state.ws.readyState === WebSocket.OPEN) state.ws.send("ping");
      }, 20000);
    };
    ws.onmessage = (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      handleMessage(msg);
    };
    ws.onclose = () => {
      if (state.ws === ws) {
        state.wsConnected = false;
        state.ws = null;
        setWsPill("offline");
        clearInterval(state.pingTimer);
        scheduleReconnect();
      }
    };
    ws.onerror = () => { try { ws.close(); } catch { /* ignore */ } };
  }
  function scheduleReconnect() {
    clearTimeout(state.reconnectTimer);
    const delay = Math.min(800 * Math.pow(1.7, state.wsRetry), 8000);
    state.wsRetry = Math.min(state.wsRetry + 1, 10);
    state.reconnectTimer = setTimeout(connectWS, delay);
  }

  function prependAlert(alert) {
    if (!state.snapshot || !alert) return;
    if (!Array.isArray(state.snapshot.alerts)) state.snapshot.alerts = [];
    const id = alert.alert_id;
    if (id && state.snapshot.alerts.some((a) => a.alert_id === id)) return;
    state.snapshot.alerts.unshift(alert);
    if (state.snapshot.alerts.length > 40) state.snapshot.alerts.length = 40;
  }

  function handleMessage(msg) {
    if (!msg || !msg.type) return;
    if (msg.type === "snapshot") {
      applySnapshot(msg);
      return;
    }
    const snap = state.snapshot;
    if (msg.type === "score_published") {
      if (!snap) { refreshSnapshot(); return; }
      snap.queue = msg.queue || snap.queue;
      snap.counts = msg.counts || snap.counts;
      snap.queue_version = msg.queue_version;
      if (msg.mode) snap.mode = msg.mode;
      if (msg.surge) snap.surge = msg.surge;
      if (typeof msg.seeding === "boolean") snap.seeding = msg.seeding;
      snap.server_time = msg.server_time || snap.server_time;
      const alert = msg.alert;
      if (alert && (alert.severity === "warning" || alert.severity === "critical")) {
        prependAlert(alert);
        showAlertBanner(alert);
      }
      renderStats();
      renderQueue();
      renderAlerts();
      renderSurge();
      renderMode();
      renderSeeding();
      if (state.selectedPatientId && msg.score && msg.score.patient_id === state.selectedPatientId) {
        loadPatientDetail(state.selectedPatientId, { silent: true });
      }
      return;
    }
    if (msg.type === "deterioration_alert") {
      if (snap) {
        prependAlert(msg.alert);
        snap.queue_version = msg.queue_version || snap.queue_version;
        snap.server_time = msg.server_time || snap.server_time;
        renderAlerts();
      }
      showAlertBanner(msg.alert);
      return;
    }
    if (msg.type === "override_recorded") {
      if (!snap) { refreshSnapshot(); return; }
      snap.queue = msg.queue || snap.queue;
      snap.counts = msg.counts || snap.counts;
      snap.queue_version = msg.queue_version;
      snap.server_time = msg.server_time || snap.server_time;
      renderStats();
      renderQueue();
      if (state.selectedPatientId && msg.item && msg.item.patient_id === state.selectedPatientId) {
        loadPatientDetail(state.selectedPatientId, { silent: true });
      }
      return;
    }
    if (msg.type === "mode_changed") {
      if (!snap) return;
      snap.mode = msg.mode || snap.mode;
      snap.llm_force_down = Boolean(msg.llm_force_down);
      snap.queue_version = msg.queue_version || snap.queue_version;
      syncOutageToggle();
      renderMode();
      renderStats();
      return;
    }
    if (msg.type === "surge_update") {
      if (!snap) return;
      snap.surge = msg.surge || snap.surge;
      renderSurge();
      return;
    }
    if (msg.type === "pong") {
      snap && (snap.lastPongAt = msg.server_time || new Date().toISOString());
    }
  }

  function applySnapshot(snap) {
    if (!snap || snap.type !== "snapshot") return;
    state.snapshot = snap;
    if (state.filter !== "all" && !(snap.queue || []).some((it) => String(it.effective_urgency) === String(state.filter))) {
      // keep the filter even when empty; the filter note offers a clear button
    }
    renderAll();
    if (state.selectedPatientId) {
      const stillThere = (snap.queue || []).some((it) => it.patient_id === state.selectedPatientId);
      if (!stillThere && $("#drawer-backdrop") && !$("#drawer-backdrop").classList.contains("hidden")) {
        closeDrawer();
      }
    }
  }

  // ------------------------------------------------------------------ rendering
  function renderAll() {
    syncOutageToggle();
    renderMode();
    renderStats();
    renderFilterNote();
    renderQueue();
    renderAlerts();
    renderSurge();
    renderSeeding();
  }

  function syncOutageToggle() {
    const toggle = $("#toggle-outage");
    if (!toggle || !state.snapshot) return;
    const down = Boolean(state.snapshot.llm_force_down || (state.snapshot.mode && state.snapshot.mode.llm_force_down));
    toggle.checked = down;
  }

  function renderMode() {
    const snap = state.snapshot;
    if (!snap) return;
    const mode = snap.mode || {};
    const gem = mode.gemini || {};
    const gDot = $("#gemini-dot");
    const gText = $("#gemini-text");
    const gPill = $("#gemini-pill");
    if (gDot && gText) {
      if (gem.state === "ok") { gDot.className = "dot dot-green"; gText.textContent = "Gemini online"; }
      else if (gem.state === "degraded") { gDot.className = "dot dot-amber"; gText.textContent = "Gemini degraded"; }
      else if (gem.state === "unknown") { gDot.className = "dot dot-amber"; gText.textContent = "Gemini untested"; }
      else { gDot.className = "dot dot-red"; gText.textContent = "Gemini unavailable"; }
      if (gPill) gPill.title = `Gemini (${gem.model || "model"}) state: ${gem.state || "unknown"}${gem.last_error ? " · " + gem.last_error : ""}`;
    }
    const banner = $("#degraded-banner");
    if (!banner) return;
    if (mode.degraded) {
      clear(banner);
      const text = mode.banner || "DEGRADED MODE — a dependency is unavailable. Nothing is silently failed.";
      const strongEl = h("strong", { text: "⚠ DEGRADED MODE" });
      const rest = text.replace(/^DEGRADED MODE\s*—\s*/i, "");
      banner.append(strongEl, h("span", { text: `— ${rest}` }));
      if (snap.llm_force_down) banner.append(h("span", { class: "tag tag-amber", text: "Simulated outage is ON" }));
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
      clear(banner);
    }
  }

  const STAT_SHORT = { 1: "Immediate", 2: "Emergent", 3: "Urgent", 4: "Standard", 5: "Low" };
  function renderStats() {
    const root = $("#stats");
    const snap = state.snapshot;
    if (!root || !snap) return;
    const c = snap.counts || {};
    const by = c.by_effective_urgency || {};
    const nodes = [];

    const filterCard = (value, cls, label, valueText, sub) => {
      const active = String(state.filter) === String(value);
      return h("button", {
        type: "button", class: `stat ${cls}`, "aria-pressed": active ? "true" : "false",
        title: value === "all" ? "Show all patients" : `Show only ${queueFilter(value).label}`,
        onClick: () => { state.filter = value; renderStats(); renderFilterNote(); renderQueue(); },
      }, h("span", { class: "stat-label", text: label }), h("span", { class: "stat-value", text: valueText }), h("span", { class: "stat-sub", text: sub }));
    };

    nodes.push(filterCard("all", "total", "In queue", String(c.total ?? 0), "all patients"));
    for (const k of [1, 2, 3, 4, 5]) {
      nodes.push(filterCard(String(k), `stat-p ${pClass(k)}`, `P${k} ${STAT_SHORT[k]}`, String(by[String(k)] ?? 0), k === 1 ? "treat first" : "effective priority"));
    }
    nodes.push(filterCard("override", "slim pinned", "Staff override", String(c.override_active ?? 0), "active overrides"));
    nodes.push(filterCard("deteriorating", "slim", "Deteriorating", String(c.deteriorating ?? 0), "need re-check"));
    nodes.push(filterCard("missing_core", "slim", "Missing core", String(c.missing_core_any ?? 0), "partial vitals"));
    root.replaceChildren(...nodes);
  }

  function renderFilterNote() {
    const note = $("#filter-note");
    if (!note) return;
    const snap = state.snapshot;
    if (!snap || state.filter === "all") { note.classList.add("hidden"); clear(note); return; }
    const f = queueFilter(state.filter);
    const total = (snap.queue || []).length;
    const shown = (snap.queue || []).filter(f.test).length;
    clear(note);
    note.append(
      h("span", { text: `Filter: showing ${f.note} — ${shown} of ${total} patients.` }),
      h("button", { type: "button", class: "btn btn-sm", text: "Clear filter", onClick: () => { state.filter = "all"; renderStats(); renderFilterNote(); renderQueue(); } }),
    );
    note.classList.remove("hidden");
  }

  function renderSeeding() {
    const note = $("#seeding-note");
    const snap = state.snapshot;
    if (!note || !snap) return;
    if (snap.seeding) {
      note.classList.remove("hidden");
      if (!state.seedingTimer) {
        state.seedingTimer = setInterval(async () => {
          const res = await fetchSnapshot();
          if (res.ok) applySnapshot(res.data);
          if (!state.snapshot || !state.snapshot.seeding) {
            clearInterval(state.seedingTimer);
            state.seedingTimer = null;
            const again = await fetchSnapshot();
            if (again.ok) applySnapshot(again.data);
          }
        }, 1500);
      }
    } else {
      note.classList.add("hidden");
      if (state.seedingTimer) { clearInterval(state.seedingTimer); state.seedingTimer = null; }
    }
  }

  function agingText(arrivalAt) {
    const d = parseDate(arrivalAt);
    if (!d) return "";
    const mins = Math.max(0, Math.floor((Date.now() - d.getTime()) / 60000));
    return `${mins}m wait`;
  }

  function news2Chip(news2) {
    if (!news2) return chip("NEWS2 —");
    const total = news2.total;
    const label = total === null || total === undefined ? "NEWS2 —" : `NEWS2 ${total}${news2.partial ? "*" : ""}`;
    let cls = "chip";
    if (total !== null && total !== undefined) {
      if (total >= 9) cls = "chip chip-red";
      else if (total >= 7) cls = "chip chip-amber";
      else if (total >= 5) cls = "chip chip-blue";
    }
    const title = total === null || total === undefined ? "No physiological parameter measured yet" : `NEWS2 total ${total} (${news2.band || "band"})${news2.partial ? " · partial: " + (news2.missing || []).join(", ") + " missing" : ""}`;
    return h("span", { class: cls, title }, h("b", { text: label }), news2.assumed_air && total !== null ? h("span", { text: " · air assumed" }) : null);
  }
  function qsofaChip(qsofa) {
    if (!qsofa) return chip("qSOFA —");
    const score = qsofa.score;
    const cls = score === null || score === undefined ? "chip" : score >= 2 ? "chip chip-red" : score === 1 ? "chip chip-amber" : "chip";
    const label = score === null || score === undefined ? "qSOFA —" : `qSOFA ${score}${qsofa.partial ? "*" : ""}`;
    const title = score === null || score === undefined ? "No qSOFA components measured yet" : `qSOFA ${score}${qsofa.partial ? " · partial: " + (qsofa.missing || []).join(", ") + " missing" : ""}`;
    return h("span", { class: cls, title }, h("b", { text: label }));
  }

  function renderCard(it) {
    const eff = Number(it.effective_urgency) || 5;
    const tags = [];
    if (it.override_active) {
      tags.push(tag("Staff override", "tag-violet"));
      if (it.pinned) tags.push(tag("Pinned", "tag-navy"));
    }
    if (it.deteriorating) tags.push(tag("▼ Worsening trend", "tag-red"));
    if (it.missing_core_count > 0) tags.push(tag(`${it.missing_core_count} core vital${it.missing_core_count > 1 ? "s" : ""} missing`, "tag-amber"));
    if (it.confirm_with_patient) tags.push(tag("Confirm with patient", "tag-amber"));
    if (it.degraded) tags.push(tag("Degraded", "tag-gray"));
    if (it.source === "surge") tags.push(tag("Surge", "tag-sim"));
    else if (it.simulated) tags.push(tag("Demo seed", "tag-sim"));

    const chips = [news2Chip(it.news2), qsofaChip(it.qsofa)];
    const flagLabels = (it.red_flag_labels && it.red_flag_labels.length ? it.red_flag_labels : (it.red_flags || []));
    if (flagLabels.length) chips.push(h("span", { class: "chip chip-red", title: "Red flags from complaint text" }, h("b", { text: "⚑" }), " " + flagLabels.join(", ")));
    const crit = (it.critical_vitals || []).map((c) => (c && c.label) || String(c));
    if (crit.length) chips.push(h("span", { class: "chip chip-red", title: "Critical vital signs" }, `Critical: ${crit.slice(0, 2).join(", ")}${crit.length > 2 ? ` +${crit.length - 2}` : ""}`));
    if (it.floors && it.floors.raised && it.floors.applied && it.floors.applied.length) {
      chips.push(h("span", { class: "chip chip-amber", title: "Deterministic safety floor raised the priority" }, `▲ Floor: ${it.floors.applied.map(ruleLabel).join(" + ")}`));
    }
    if (it.deteriorating && it.trend_summary) chips.push(h("span", { class: "chip chip-red", title: "What changed vs previous reading" }, `Δ ${it.trend_summary}`));
    if (it.top_factors && it.top_factors.length) chips.push(h("span", { class: "chip chip-plain", title: "Top model factor" }, `Top factor: ${it.top_factors[0].label || it.top_factors[0].feature}`));

    const nameBits = [h("span", { class: "q-name", text: it.label || it.patient_id }), h("span", { class: "q-demo", text: it.patient_id })];
    if (it.age) nameBits.push(h("span", { class: "q-demo", text: `· ${it.age}${it.sex ? it.sex[0].toUpperCase() : ""}` }));

    return h("article", {
      class: `qcard ${pClass(eff)}${it.override_active ? " is-override" : ""}`,
      tabindex: "0", role: "button", dataset: { patient: it.patient_id },
      "aria-label": `${it.label || it.patient_id}, priority ${pLabel(eff)}, ${it.reason || ""}. Open details.`,
      onClick: (ev) => { if (!ev.target.closest("button, a")) openPatient(it.patient_id); },
      onKeydown: (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); openPatient(it.patient_id); } },
    },
      h("div", { class: "qcard-left" },
        h("span", { class: "q-rank", text: `#${it.rank ?? "–"}` }),
        h("span", { class: `pbadge ${pClass(eff)}`, text: `P${eff}`, title: `Effective priority: ${pLabel(eff)}` }),
        h("span", { class: "p-label", text: PRIORITY[eff] ? PRIORITY[eff].label : "" }),
        it.override_active ? h("span", { class: "p-override-badge", text: "ovr" }) : null,
      ),
      h("div", { class: "qcard-main" },
        h("div", { class: "qcard-head" }, nameBits, tags),
        h("div", { class: "q-reason", text: it.reason || "No reason recorded." }),
        it.override_active && it.override ? h("div", { class: "q-override-line" },
          h("b", { text: `Staff set P${it.override.new_urgency} (${it.override.new_label})` }),
          ` — “${it.override.reason}” · model suggested P${it.model_suggestion} ${pLabel(it.model_suggestion)} · by ${it.override.actor}`,
        ) : null,
        h("div", { class: "q-complaint", title: it.complaint_text || "" },
          h("span", { class: "lang-tag", text: LANG_SHORT[it.complaint_lang] || "EN" }),
          `“${it.complaint_text || ""}”`,
        ),
        h("div", { class: "q-chips" }, chips),
      ),
      h("div", { class: "qcard-side" },
        h("div", { class: "q-side-top" },
          h("div", { class: "q-score-line", title: `Machine priority P${it.machine_urgency}; raw model suggestion P${it.model_suggestion}` },
            "Machine ", strong(`P${it.machine_urgency}`), " · Model ", strong(`P${it.model_suggestion}`),
          ),
          h("span", { class: "q-time", title: `Arrived ${fmtDateTime(it.arrival_at)}`, text: `Arr ${fmtTime(it.arrival_at)} · ${agingText(it.arrival_at)}` }),
        ),
        h("div", { class: "q-side-flags" }, sourceTag(it.reason_source)),
        h("span", { class: "q-open", text: "Details ›" }),
      ),
    );
  }

  function renderQueue() {
    const snap = state.snapshot;
    const list = $("#queue-list");
    const empty = $("#queue-empty");
    if (!snap || !list) return;
    const all = snap.queue || [];
    const filter = queueFilter(state.filter);
    const items = all.filter(filter.test);
    if (empty) empty.classList.toggle("hidden", all.length > 0);
    if (all.length > 0 && items.length === 0) {
      const isPriority = ["1", "2", "3", "4", "5"].includes(String(state.filter));
      list.replaceChildren(h("div", { class: "empty-state" },
        h("h3", { text: isPriority ? `No P${state.filter} ${pLabel(state.filter)} patients right now` : "No patients match this filter right now" }),
        h("p", { class: "muted", text: "The queue has changed since this filter was applied." }),
        h("button", { type: "button", class: "btn btn-primary", text: "Show all patients", onClick: () => { state.filter = "all"; renderStats(); renderFilterNote(); renderQueue(); } }),
      ));
      return;
    }
    list.replaceChildren(...items.map(renderCard));
  }

  function renderAlerts() {
    const feed = $("#alerts-feed");
    const badge = $("#alerts-count");
    const snap = state.snapshot;
    if (!feed) return;
    const alerts = (snap && snap.alerts) || [];
    if (badge) badge.textContent = String(alerts.length);
    if (!alerts.length) {
      feed.replaceChildren(h("div", { class: "empty-note small muted", text: "No alerts yet. Add a reading or inject a deterioration." }));
      return;
    }
    feed.replaceChildren(...alerts.map((a) => h("button", {
      type: "button", class: `alert-item sev-${a.severity || "info"}`, dataset: { patient: a.patient_id || "" },
      title: "Open patient detail", onClick: () => a.patient_id && openPatient(a.patient_id),
    },
      h("span", { class: "alert-title", text: a.title || "Change alert" }),
      h("span", { class: "alert-msg", text: a.message || "" }),
      h("span", { class: "alert-meta" },
        h("span", { text: fmtTime(a.created_at) }),
        a.alert_id ? h("span", { class: "mono", text: a.alert_id }) : null,
        a.source ? h("span", { text: `· ${a.source === "surge" ? "surge sim" : a.source}` }) : null,
        (a.from_urgency && a.to_urgency) ? h("span", { text: `· P${a.from_urgency}→P${a.to_urgency}` }) : null,
      ),
    )));
  }

  function renderSurge() {
    const snap = state.snapshot;
    if (!snap) return;
    const s = snap.surge || {};
    const badge = $("#surge-status-badge");
    const wrap = $("#surge-progress-wrap");
    const fill = $("#surge-progress-fill");
    const meta = $("#surge-meta");
    const btn = $("#btn-surge");
    const hint = $("#surge-hint");
    const status = s.status || "idle";
    const running = status === "running";
    const completed = status === "completed";
    // the backend reports a crashed run as "failed"; treat it (and cancelled) as an error state
    const errored = status === "failed" || status === "error" || status === "cancelled";
    const totalBatches = Math.max(0, Number(s.batches_total ?? 1));
    const remaining = s.batches_remaining === undefined
      ? (completed || running || errored ? 0 : 1)
      : Math.max(0, Number(s.batches_remaining));
    const nextBatch = s.next_batch ?? null;
    const exhausted = !running && remaining === 0;

    if (badge) {
      badge.textContent = running ? "running" : completed ? "completed" : errored ? "error" : "idle";
      badge.className = "badge " + (running ? "badge-running" : completed ? "badge-completed" : errored ? "badge-error" : "badge-muted");
    }
    if (wrap) wrap.classList.toggle("hidden", !(running || completed || errored));
    const dur = Number(s.sim_duration_min || 60);
    const min = Number(s.sim_minute || 0);
    const pct = Math.max(0, Math.min(100, dur > 0 ? (min / dur) * 100 : 0));
    if (fill) fill.style.width = `${pct.toFixed(1)}%`;
    const prog = $("#surge-progress");
    if (prog) prog.setAttribute("aria-valuenow", String(Math.round(min)));
    if (meta) {
      meta.replaceChildren(...[
        totalBatches > 1 ? h("span", {}, "run ", strong(`${s.batch || "—"}/${totalBatches}`)) : null,
        h("span", {}, "· ", strong(`${fmtNum(min, 1)}/${dur}`), " sim min"),
        h("span", {}, "· ", strong(`${s.arrived ?? 0}/${s.total ?? 0}`), " arrived"),
        h("span", {}, "· ", strong(`${s.scored ?? 0}`), " scored"),
        h("span", {}, "· follow-ups ", strong(`${s.followups_done ?? 0}/${s.followups_total ?? 0}`)),
        h("span", {}, "· live Gemini ", strong(`${s.featured_used_live ?? 0}/${s.featured_gemini ?? 0}`)),
        s.pending_arrivals ? h("span", {}, "· ", strong(`${s.pending_arrivals}`), " pending") : null,
        s.pending_followups ? h("span", {}, "· ", strong(`${s.pending_followups}`), " follow-ups due") : null,
      ].filter(Boolean));
    }
    if (btn) {
      btn.disabled = running || state.surgeBusy || Boolean(snap.seeding) || exhausted;
      btn.textContent = running ? "Surge running…"
        : state.surgeBusy ? "Starting surge…"
        : exhausted ? "All surge batches used"
        : (totalBatches > 1 && nextBatch) ? `▶ Run 40-patient surge (batch ${nextBatch}/${totalBatches})`
        : completed ? "Run surge again" : "▶ Run 40-patient surge";
    }
    if (hint) {
      if (running) hint.textContent = `Batch ${s.batch || "—"} of ${totalBatches || 1}: arrivals, follow-up readings and re-scores stream live over WebSocket on the same triage pipeline. Watch the alerts feed.`;
      else if (errored) hint.textContent = `Surge stopped with an error: ${s.error || "unknown error"}. Reset demo data before running again.`;
      else if (exhausted) hint.textContent = `All ${totalBatches || "available"} surge batches used. Reset demo data to run clean surges again.`;
      else if (completed) hint.textContent = `Completed batch ${s.batch || "—"} of ${totalBatches || 1}: ${s.arrived ?? 0} synthetic arrivals and ${s.followups_done ?? 0} follow-up readings processed. ${remaining} surge batch${remaining === 1 ? "" : "es"} still available.`;
      else if (totalBatches > 1 && nextBatch) hint.textContent = `Next: batch ${nextBatch} of ${totalBatches} (${remaining} available) — compressed clock ≈ 40 s. The first 2 featured arrivals call live Gemini; the bulk use local NLP + template reasons tagged “simulated”.`;
      else hint.textContent = "Compressed clock ≈ 40 s. The first 2 featured arrivals call live Gemini; the bulk use local NLP + template reasons tagged “simulated”.";
    }
  }

  // ------------------------------------------------------------------ patient drawer
  function openPatient(pid) {
    if (!pid) return;
    state.selectedPatientId = pid;
    state.detail = null;
    const backdrop = $("#drawer-backdrop");
    backdrop.classList.remove("hidden");
    $("#drawer-title").textContent = "Loading patient…";
    $("#drawer-sub").textContent = pid;
    const body = $("#drawer-body");
    clear(body);
    for (let i = 0; i < 5; i++) body.append(h("div", { class: "d-section" }, h("div", { class: "skeleton", style: `width:${55 + i * 7}%;margin-bottom:8px` }), h("div", { class: "skeleton", style: "width:92%;margin-bottom:6px" }), h("div", { class: "skeleton", style: "width:70%" })));
    loadPatientDetail(pid);
  }

  function closeDrawer() {
    state.selectedPatientId = null;
    state.detail = null;
    state.detailLoading = false;
    const backdrop = $("#drawer-backdrop");
    if (backdrop) backdrop.classList.add("hidden");
  }

  async function loadPatientDetail(pid, opts = {}) {
    // No early-return guard: if the user clicks another patient mid-fetch, the
    // response for the stale patient is discarded by the selectedPatientId check below.
    if (!opts.silent) state.detailLoading = true;
    const res = await api("GET", `/api/patients/${encodeURIComponent(pid)}`);
    if (!opts.silent) state.detailLoading = false;
    if (state.selectedPatientId !== pid) return;
    if (!res.ok) {
      if (!opts.silent) {
        showToast("Could not load patient", res.data.message || "Patient may have been removed by a reset.", "error");
        closeDrawer();
      } else if (res.status === 404) {
        closeDrawer();
      }
      return;
    }
    state.detail = res.data;
    renderDrawer(res.data);
  }

  function section(title, ...children) {
    return h("section", { class: "d-section" }, h("h3", { text: title }), ...children);
  }
  function kv(k, v) {
    return h("div", {}, h("div", { class: "k", text: k }), h("div", { class: "v" }, v));
  }
  function table(headers, rows, cls = "") {
    const thead = h("thead", {}, h("tr", {}, headers.map((x) => h("th", { text: x }))));
    const tbody = h("tbody", {}, rows.map((r) => h("tr", {}, r.map((cell) => h("td", {}, cell.nodeType ? cell : String(cell ?? "—"))))));
    return h("div", { class: "table-wrap" }, h("table", { class: `data-table ${cls}` }, thead, tbody));
  }

  function renderDrawer(data) {
    const it = data.item;
    const patient = data.patient;
    const pl = data.latest_payload || {};
    const body = $("#drawer-body");
    if (!it) {
      $("#drawer-title").textContent = patient.label || patient.patient_id;
      clear(body);
      body.append(section("Not scored yet", h("p", { class: "muted", text: "This patient has no published score." })));
      return;
    }
    const eff = Number(it.effective_urgency) || 5;
    $("#drawer-title").textContent = patient.label || patient.patient_id;
    $("#drawer-sub").textContent = `${patient.patient_id} · ${patient.age}y ${patient.sex} · arrived ${fmtDateTime(patient.arrival_at)}${patient.source === "surge" ? " · surge simulator" : patient.simulated ? " · demo seed" : ""}`;

    const nodes = [];

    // -------- overview ---------------------------------------------------------
    const top = h("div", { class: "d-top" },
      h("div", { class: `d-priority-big ${pClass(eff)}` },
        h("span", { class: `pbadge ${pClass(eff)}`, text: `P${eff}` }),
        h("span", { class: "pl" }, h("b", { text: PRIORITY[eff].label }), h("span", { text: it.override_active ? "Effective priority · staff override" : "Effective priority" })),
      ),
      it.override_active ? tag("Staff override active", "tag-violet") : null,
      it.pinned ? tag("Pinned", "tag-navy") : null,
      it.deteriorating ? tag("▼ Worsening trend", "tag-red") : null,
      it.degraded ? tag("Degraded score", "tag-gray") : null,
      it.confirm_with_patient ? tag("Confirm with patient", "tag-amber") : null,
      it.source === "surge" ? tag("Surge simulated", "tag-sim") : it.simulated ? tag("Demo seed", "tag-sim") : null,
    );
    const kvGrid = h("div", { class: "d-kv", style: "margin-top:10px" },
      kv("Machine priority", `P${it.machine_urgency} ${pLabel(it.machine_urgency)}`),
      kv("Model suggestion", `P${it.model_suggestion} ${pLabel(it.model_suggestion)}`),
      kv("ML → floor", `P${it.ml_level ?? "—"} → P${it.floors?.floor_level ?? "—"}`),
      kv("Rank in queue", `#${it.rank ?? "—"}`),
      kv("Latest reading", `#${it.reading_seq ?? "—"} of ${data.readings.length}`),
      kv("Last scored", fmtDateTime(it.scored_at)),
      kv("Reason source", sourceLabel(it.reason_source)),
      kv("Model / rules", `${it.model_version || "—"} · ${it.rules_version || "—"}`),
    );
    const actions = h("div", { class: "d-actions", style: "margin-top:10px" },
      h("button", { type: "button", class: "btn btn-primary btn-sm", text: "＋ Add reading / re-score", onClick: () => openReadingModal(patient.patient_id) }),
      h("button", { type: "button", class: "btn btn-sm", text: it.override_active ? "Change override" : "Override priority", onClick: () => openOverrideModal(patient.patient_id) }),
      it.override_active ? h("button", { type: "button", class: "btn btn-sm", text: "Clear override", onClick: () => clearOverrideFlow(patient.patient_id) }) : null,
      h("button", { type: "button", class: "btn btn-warn-outline btn-sm", text: "Inject deterioration for this patient", onClick: () => deteriorate(patient.patient_id) }),
    );
    nodes.push(section("Priority overview", top, kvGrid, actions));

    // -------- active override callout -------------------------------------------
    if (it.override_active && it.override) {
      const ov = it.override;
      nodes.push(h("div", { class: "d-override-box" },
        h("div", { class: "ov-title", text: "Staff override — staff judgement wins" }),
        h("div", { class: "ov-reason", text: `“${ov.reason}”` }),
        h("div", { class: "ov-meta" },
          h("span", { text: `Set to P${ov.new_urgency} ${ov.new_label}` }),
          h("span", { text: `by ${ov.actor}` }),
          h("span", { text: fmtDateTime(ov.created_at) }),
          ov.pin_to_top ? h("span", { text: "Pinned to top of band" }) : null,
          h("span", { class: "mono", text: ov.override_id }),
        ),
        h("div", { class: "small", text: `Machine priority P${it.machine_urgency} and model suggestion P${it.model_suggestion} are preserved. Future re-scores keep this override until cleared.` }),
      ));
    }

    // -------- reason ------------------------------------------------------------
    const expl = pl.explanation || {};
    const guard = expl.guardrail || {};
    const reasonBits = [h("div", { class: "d-reason", text: it.reason || "—" })];
    if (it.reason_template && it.reason_template !== it.reason) {
      reasonBits.push(h("div", { class: "d-sub" }, h("b", { text: "Grounded template: " }), it.reason_template));
    }
    const reasonTags = [sourceTag(it.reason_source), tag(`reason lang: ${LANG_LABEL[it.reason_lang] || it.reason_lang || "en"}`, "tag-gray")];
    if ((it.citations || []).length) reasonTags.push(tag(`cites ${it.citations.join(", ")}`, "tag-blue"));
    if (guard.checked) reasonTags.push(tag(guard.passed ? "reason guardrail passed" : "reason guardrail rejected draft", guard.passed ? "tag-green" : "tag-amber"));
    (it.degraded_reasons || []).forEach((r) => reasonTags.push(tag(degradedLabel(r), "tag-amber")));
    reasonBits.push(h("div", { class: "pill-list", style: "margin-top:7px" }, reasonTags));
    if (guard.violations && guard.violations.length) {
      reasonBits.push(h("div", { class: "d-sub" }, h("b", { text: "Guardrail violations: " }), guard.violations.join("; ")));
    }
    (it.quality_flags || []).forEach((f) => reasonBits.push(h("div", { class: "d-sub" }, h("b", { text: "Quality flag: " }), qualityLabel(f))));
    if (it.confirm_with_patient) reasonBits.push(h("div", { class: "d-sub", text: "Extraction confidence was low — confirm the complaint details with the patient." }));
    nodes.push(section("Why this priority", ...reasonBits));

    // -------- vitals ------------------------------------------------------------
    const readings = data.readings || [];
    const latest = readings.length ? readings[readings.length - 1] : null;
    if (latest) {
      const v = latest.vitals || {};
      const vrows = VITAL_SPECS.map((spec) => {
        const raw = v[spec.key];
        let cell;
        if (raw === null || raw === undefined) cell = h("span", { class: "missing-val", text: "not measured" });
        else {
          const clsName = spec.cls(raw);
          cell = h("span", { class: clsName === "crit" ? "vital-crit" : clsName === "warn" ? "vital-warn" : "", text: `${spec.fmt(raw)}${clsName === "crit" ? "  ● critical" : clsName === "warn" ? "  ● abnormal" : ""}` });
        }
        return [spec.label, cell];
      });
      const vitalBits = [
        h("div", { class: "d-sub", style: "margin:0 0 6px" },
          h("b", { text: `Latest reading #${latest.seq}` }), ` · recorded ${fmtDateTime(latest.received_at)} · completeness ${fmtPct(pl.clinical?.completeness)}`,
          (it.missing_core || []).length ? ` · missing core: ${(it.missing_core || []).join(", ")}` : "",
        ),
        h("table", { class: "d-vitals" }, h("tbody", {}, vrows.map(([k, c]) => h("tr", {}, h("td", { text: k }), h("td", {}, c))))),
      ];
      if (it.deteriorating && it.trend_summary) {
        vitalBits.unshift(h("div", { class: "form-errors", style: "margin-bottom:4px" }, h("strong", { text: "Worsening trend vs previous reading" }), h("div", { text: it.trend_summary })));
      }
      if ((it.trend_changes || []).length) {
        vitalBits.push(h("div", { class: "pill-list", style: "margin-top:7px" }, it.trend_changes.map((c) => chip(String(c)))));
      }
      const vlist = patient.history && patient.history.length ? ` · history: ${patient.history.join(", ").replace(/_/g, " ")}` : "";
      vitalBits.push(h("div", { class: "d-sub", text: `Complaint (${LANG_LABEL[it.complaint_lang] || it.complaint_lang}): “${patient.complaint_text}”${vlist}` }));
      nodes.push(section("Latest vitals & trend", ...vitalBits));
    }

    // -------- clinical rules ----------------------------------------------------
    const clinical = pl.clinical || {};
    const news2 = clinical.news2 || it.news2 || {};
    const qsofa = clinical.qsofa || it.qsofa || {};
    const floors = pl.floors || {};
    const clinBits = [];
    const newsLine = h("div", { class: "pill-list" },
      h("span", { class: "tag tag-blue", text: `NEWS2 ${news2.total ?? "—"}${news2.partial ? "*" : ""} · ${news2.band || "unknown"}${news2.any_three ? " · any-3 present" : ""}` }),
      ...Object.entries(news2.components || {}).map(([k, val]) => chip(`${NEWS_LABEL[k] || k} ${val}`)),
    );
    clinBits.push(h("h4", { text: "NEWS2 (Scale 1, room air assumed when oxygen unknown)" }), newsLine);
    clinBits.push(h("h4", { text: "qSOFA" }),
      h("div", { class: "pill-list" },
        h("span", { class: `tag ${Number(qsofa.score) >= 2 ? "tag-red" : "tag-gray"}`, text: `qSOFA ${qsofa.score ?? "—"}${qsofa.partial ? "*" : ""}${qsofa.positive ? " · positive" : ""}` }),
        ...Object.entries(qsofa.components || {}).map(([k, val]) => chip(`${QSOFA_LABEL[k] || k}: ${val ? "yes" : "no"}`)),
        ...(news2.partial || qsofa.partial ? [chip("* partial — some parameters not measured; never imputed", "chip-plain")] : []),
      ),
    );
    clinBits.push(h("h4", { text: "Deterministic safety floors" }));
    const floorNote = h("div", { class: "d-sub", style: "margin:0 0 5px" },
      `Model P${floors.ml_level ?? "—"} · strongest floor P${floors.floor_level ?? "—"} · machine priority P${floors.machine_urgency ?? "—"}. `,
      floors.raised ? "A floor raised the priority." : "No floor raised the priority.",
    );
    clinBits.push(floorNote);
    const applied = floors.applied || [];
    const triggered = floors.triggered || [];
    const floorList = h("div", {});
    if (!triggered.length) floorList.append(h("div", { class: "d-sub", text: "No floor rule matched this reading." }));
    triggered.forEach((t) => {
      const isApplied = applied.some((a) => a.rule === t.rule && a.level === t.level);
      floorList.append(h("div", { class: "rule-item" },
        h("span", { class: `rule-dot ${isApplied ? "applied" : "triggered"}` }),
        h("div", {},
          h("div", {}, h("span", { class: "rule-code", text: t.rule }), " · ", ruleLabel(t.rule), " → ", h("b", { text: `P${t.level}` }), isApplied ? " (sets the floor)" : " (higher floor applied)"),
          h("div", { class: "rule-detail", text: t.detail || "" }),
        ),
      ));
    });
    clinBits.push(floorList);
    const flags = it.red_flag_labels || it.red_flags || [];
    clinBits.push(h("h4", { text: "Red flags & critical vitals" }),
      h("div", { class: "pill-list" },
        flags.length ? flags.map((f) => tag(String(f), "tag-red")) : tag("No red flags detected", "tag-gray"),
        ...(it.critical_vitals || []).map((c) => tag((c && c.label) || String(c), "tag-red")),
      ),
    );
    nodes.push(section("Clinical rules (NEWS2 · qSOFA · floors)", ...clinBits));

    // -------- ML model ----------------------------------------------------------
    const model = pl.model || {};
    const probs = model.probs || {};
    const modelBits = [];
    const probRows = [1, 2, 3, 4, 5].map((k) => {
      const p = Number(probs[String(k)] ?? 0);
      return h("div", { class: `prob-row ${pClass(k)}` },
        h("span", { class: "prob-label" }, `P${k}`, h("small", { text: PRIORITY[k].label })),
        h("div", { class: "prob-track" }, h("div", { class: "prob-fill", style: `width:${Math.max(p > 0 ? 1 : 0, Math.min(100, p * 100)).toFixed(1)}%` })),
        h("span", { class: "prob-val", text: fmtPct(p) }),
      );
    });
    modelBits.push(...probRows);
    modelBits.push(h("div", { class: "d-kv", style: "margin-top:8px" },
      kv("Raw argmax", `P${model.raw_level ?? "—"}`),
      kv("ML suggestion", `P${model.ml_level ?? "—"} · ${model.ml_label || ""}`),
      kv("Expected level", fmtNum(model.expected_level, 2)),
      kv("Uncertainty", fmtNum(model.uncertainty, 3)),
      kv("P(next more urgent)", fmtPct(model.probability_next_more_urgent)),
      kv("Scorer", pl.scorer_kind || "—"),
    ));
    if (model.fallback_error) modelBits.push(h("div", { class: "form-errors", style: "margin-top:8px" }, h("strong", { text: "Model fallback used" }), h("div", { text: model.fallback_error })));
    const factors = it.top_factors || [];
    if (factors.length) {
      modelBits.push(h("h4", { text: "Top SHAP factors (log-odds push toward urgency)" }));
      modelBits.push(h("div", { class: "factor-list" }, factors.map((f) => h("div", { class: "factor-item" },
        h("b", { text: f.label || f.feature }), h("span", { text: `${Number(f.contribution) >= 0 ? "+" : ""}${fmtNum(Number(f.contribution), 2)}` }),
      ))));
    }
    modelBits.push(h("div", { class: "d-sub", text: "HistGradientBoosting with cost-sensitive decision policy. Probabilities are model outputs on synthetic data, not clinical probabilities. The safety floors above decide the machine priority." }));
    nodes.push(section("ML urgency model (decision support only)", ...modelBits));

    // -------- evidence ----------------------------------------------------------
    const evidence = pl.evidence || [];
    const cited = new Set(it.citations || []);
    const evBits = [];
    if (!evidence.length) evBits.push(h("div", { class: "d-sub", text: "No evidence chunks were retrieved for this score." }));
    evidence.forEach((e) => {
      const id = e.id || e.chunk_id || "E?";
      evBits.push(h("div", { class: "evidence-item" },
        h("div", { class: "evidence-head" },
          h("span", { class: "evidence-id", text: id }),
          h("span", { class: "evidence-source", text: e.source || e.doc_id || "protocol" }),
          cited.has(id) ? tag("cited in reason", "tag-green") : null,
          e.score !== undefined ? chip(`score ${fmtNum(Number(e.score), 2)}`) : null,
        ),
        h("div", { class: "evidence-text", text: e.text || "" }),
      ));
    });
    if (pl.retrieval) {
      const r = pl.retrieval;
      evBits.push(h("div", { class: "d-sub", text: `Retrieval: ${r.backend || r.method || "hybrid"}${r.degraded ? " (degraded)" : ""} — BM25 + TF-IDF fusion with knowledge-graph boost; evidence is protocol context, never a diagnosis.` }));
    }
    nodes.push(section("Retrieved protocol evidence", ...evBits));

    // -------- score history -----------------------------------------------------
    const hist = (data.score_history || []).slice().reverse();
    if (hist.length) {
      nodes.push(section("Score history (immutable events)",
        table(["#", "When", "Read", "Model", "Machine", "Effective", "Reason / flags"], hist.map((s) => [
          `SC-${pad2(s.seq)}`,
          fmtDateTime(s.created_at),
          `#${s.reading_seq ?? "—"}`,
          `P${s.model_suggestion}`,
          h("span", { class: `tag tag-${pClass(s.machine_urgency)}`, text: `P${s.machine_urgency} ${pLabel(s.machine_urgency)}` }),
          h("span", {}, `P${s.effective_urgency ?? "—"} ${s.effective_label || ""}${s.override_active ? " (override)" : ""}`),
          h("div", {},
            h("div", { class: "reason-cell", text: s.reason || "" }),
            h("div", { class: "small muted" }, [
              sourceLabel(s.explanation_source),
              s.degraded ? " · degraded" : "",
              (s.floors_applied || []).length ? ` · floors: ${s.floors_applied.map(ruleLabel).join(", ")}` : "",
            ].join("")),
            s.trend_summary ? h("div", { class: "small", style: "color:var(--danger);font-weight:600", text: `Δ ${s.trend_summary}` }) : null,
          ),
        ])),
      ));
    }

    // -------- override log ------------------------------------------------------
    const ovs = (data.overrides || []).slice().reverse();
    if (ovs.length) {
      nodes.push(section("Override log (append-only)",
        table(["ID", "When", "Action", "Priority", "Model", "Actor", "Reason"], ovs.map((o) => [
          o.override_id, fmtDateTime(o.created_at), o.action === "override" ? `set → P${o.new_urgency}` : "cleared",
          `${o.previous_urgency !== null && o.previous_urgency !== undefined ? "P" + o.previous_urgency + " → " : ""}${o.new_urgency ? "P" + o.new_urgency : "machine P" + o.machine_urgency}`,
          `P${o.model_suggestion}`, o.actor, `${o.reason}${o.pin_to_top ? " · pinned" : ""}`,
        ])),
      ));
    }

    // -------- patient audit -----------------------------------------------------
    const audit = (data.audit || []).slice().reverse();
    if (audit.length) {
      nodes.push(section("Audit trail for this patient",
        table(["Event", "Time", "Type", "Actor", "Summary"], audit.map((a) => [
          a.event_id, fmtTime(a.ts), h("span", { class: "ev-type", text: a.event_type }), a.actor, a.summary,
        ])),
      ));
    }

    body.replaceChildren(...nodes);
  }

  // ------------------------------------------------------------------ forms helpers
  function clearFormErrors(form) {
    if (!form) return;
    $$(".form-errors", form).forEach((box) => { box.classList.add("hidden"); clear(box); });
    $$(".field-error", form).forEach((e) => { e.textContent = ""; });
    $$(".field.invalid", form).forEach((f) => f.classList.remove("invalid"));
  }

  function showFormErrors(form, errorBox, detail) {
    const message = (detail && detail.message) || "Request failed. Nothing was stored.";
    const errors = (detail && Array.isArray(detail.errors)) ? detail.errors : [];
    clear(errorBox);
    errorBox.append(h("strong", { text: message }));
    if (errors.length) {
      errorBox.append(h("ul", {}, errors.map((e) => h("li", { text: `${e.field ? prettyField(e.field) + ": " : ""}${e.message || ""}` }))));
    }
    errorBox.classList.remove("hidden");
    let firstInput = null;
    for (const e of errors) {
      if (!e.field) continue;
      const errEl = form.querySelector(`[data-error-for="${e.field}"]`);
      if (errEl) {
        errEl.textContent = e.message || "Invalid value";
        const field = errEl.closest(".field");
        if (field) field.classList.add("invalid");
        if (!firstInput) firstInput = field ? field.querySelector("input, select, textarea") : null;
      }
    }
    if (firstInput) firstInput.focus({ preventScroll: false });
    errorBox.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  const FIELD_PRETTY = { age: "Age", complaint_text: "Complaint", sex: "Sex", complaint_lang: "Language", reason: "Reason", actor: "Recorded by", new_urgency: "Priority", "vitals.hr": "Heart rate", "vitals.rr": "Respiratory rate", "vitals.spo2": "SpO₂", "vitals.sbp": "Systolic BP", "vitals.dbp": "Diastolic BP", "vitals.temp_c": "Temperature", "vitals.consciousness": "Consciousness", "vitals.on_oxygen": "On oxygen", vitals: "Vitals", history: "History" };
  function prettyField(f) { return FIELD_PRETTY[f] || String(f).replace(/^vitals\./, "").replace(/_/g, " "); }

  function setBtnBusy(btn, busy, busyText) {
    if (!btn) return;
    if (busy) {
      if (!btn.dataset.idleText) btn.dataset.idleText = btn.textContent;
      btn.disabled = true;
      if (busyText) btn.textContent = busyText;
    } else {
      btn.disabled = false;
      if (btn.dataset.idleText) { btn.textContent = btn.dataset.idleText; delete btn.dataset.idleText; }
    }
  }

  function openModal(id) {
    const m = document.getElementById(id);
    if (!m) return;
    m.classList.remove("hidden");
    const focusable = m.querySelector("input:not([type=hidden]):not([disabled]), select, textarea, button");
    setTimeout(() => { if (focusable) focusable.focus(); }, 30);
  }
  function closeModal(id) {
    const m = document.getElementById(id);
    if (m) m.classList.add("hidden");
  }
  function closeTopLayer() {
    const openModals = $$(".modal-backdrop").filter((m) => !m.classList.contains("hidden"));
    if (openModals.length) {
      const top = openModals.sort((a, b) => (Number(a.style.zIndex) || 0) - (Number(b.style.zIndex) || 0)).pop();
      top.classList.add("hidden");
      return;
    }
    if (!$("#drawer-backdrop").classList.contains("hidden")) closeDrawer();
  }

  // -------- vitals form helpers ------------------------------------------------
  function setVital(container, key, value) {
    const el = container.querySelector(`[data-vital="${key}"]`);
    if (!el) return;
    el.value = value === null || value === undefined ? "" : String(value);
  }
  function fillVitals(container, vitals) {
    const v = vitals || {};
    for (const spec of VITAL_SPECS) setVital(container, spec.key, v[spec.key]);
  }
  function readVitals(container) {
    const out = {};
    $$("[data-vital]", container).forEach((el) => {
      const key = el.dataset.vital;
      const raw = (el.value ?? "").trim();
      if (raw === "") return;
      if (key === "on_oxygen") { out[key] = raw === "true"; return; }
      if (key === "consciousness") { out[key] = raw; return; }
      const num = Number(raw);
      if (Number.isFinite(num)) out[key] = num;
    });
    return out;
  }

  // Client-side mirror of the backend plausibility ranges: intake is blocked
  // before any request is sent when a measurement cannot be real.
  const VITAL_RANGES = {
    hr: { lo: 20, hi: 300, unit: "bpm" },
    rr: { lo: 4, hi: 70, unit: "/min" },
    spo2: { lo: 50, hi: 100, unit: "%" },
    sbp: { lo: 40, hi: 300, unit: "mmHg" },
    dbp: { lo: 20, hi: 200, unit: "mmHg" },
    temp_c: { lo: 30, hi: 45, unit: "°C" },
  };

  function validateVitalRanges(vitals) {
    const errors = [];
    for (const [key, r] of Object.entries(VITAL_RANGES)) {
      const v = vitals[key];
      if (v === undefined || v === null) continue;
      if (typeof v !== "number" || !Number.isFinite(v)) {
        errors.push({ field: `vitals.${key}`, message: `${prettyField(`vitals.${key}`)} must be a number.` });
        continue;
      }
      if (v < r.lo || v > r.hi) {
        errors.push({
          field: `vitals.${key}`,
          message: `${prettyField(`vitals.${key}`)} ${v} ${r.unit} is outside the plausible range (${r.lo}–${r.hi} ${r.unit}). Check the reading and re-enter.`,
        });
      }
    }
    const { sbp, dbp } = vitals;
    if (typeof sbp === "number" && typeof dbp === "number" && dbp >= sbp) {
      errors.push({ field: "vitals.dbp", message: "Diastolic BP must be lower than systolic BP." });
    }
    return errors;
  }

  // -------- intake modal --------------------------------------------------------
  const EXAMPLES = {
    chest: {
      age: 64, sex: "male", complaint_lang: "en", history: ["hypertension"],
      complaint_text: "Severe chest pain since 40 minutes, heavy pressure in my chest and sweating, pain spreading to the left arm. I have high blood pressure.",
      vitals: { hr: 112, rr: 24, spo2: 93, sbp: 96, dbp: 62, temp_c: 36.9, consciousness: "alert", on_oxygen: false },
    },
    fever: {
      age: 31, sex: "female", complaint_lang: "en", history: [],
      complaint_text: "High fever since yesterday with chills and body ache, vomiting twice. Feeling very weak.",
      vitals: { hr: 108, rr: 20, temp_c: 39.2 },
    },
    trauma: {
      age: 27, sex: "male", complaint_lang: "en", history: [],
      complaint_text: "Road traffic accident one hour ago, deep cut on right thigh bleeding heavily, pain in right leg. No known illness.",
      vitals: {},
    },
    impossible: {
      age: 44, sex: "male", complaint_lang: "en", history: [],
      complaint_text: "Fever and cough for two days. (This example intentionally has impossible vitals: HR 420 and SpO₂ 130%.)",
      vitals: { hr: 420, rr: 18, spo2: 130, sbp: 120, dbp: 80, temp_c: 36.8, consciousness: "alert", on_oxygen: false },
    },
  };

  function resetIntakeForm() {
    const form = $("#intake-form");
    form.reset();
    fillVitals(form, {});
    clearFormErrors(form);
    $("#in-error-summary")?.classList.add("hidden");
  }
  function applyExample(name) {
    const ex = EXAMPLES[name];
    if (!ex) return;
    const form = $("#intake-form");
    clearFormErrors(form);
    $("#in-age").value = ex.age;
    $("#in-sex").value = ex.sex;
    $("#in-lang").value = ex.complaint_lang;
    $("#in-complaint").value = ex.complaint_text;
    $$('input[name="history"]', form).forEach((cb) => { cb.checked = ex.history.includes(cb.value); });
    fillVitals(form, ex.vitals);
  }

  async function submitIntake(ev) {
    ev.preventDefault();
    const form = $("#intake-form");
    const errBox = $("#intake-errors");
    clearFormErrors(form);
    const ageRaw = $("#in-age").value.trim();
    const complaint = $("#in-complaint").value.trim();
    let clientBad = false;
    if (!ageRaw || !Number.isInteger(Number(ageRaw)) || Number(ageRaw) < 18 || Number(ageRaw) > 120) {
      const el = form.querySelector('[data-error-for="age"]'); if (el) el.textContent = "Enter an integer age between 18 and 120.";
      $("#in-age").closest(".field")?.classList.add("invalid"); clientBad = true;
    }
    if (!complaint) {
      const el = form.querySelector('[data-error-for="complaint_text"]'); if (el) el.textContent = "Complaint text is required.";
      $("#in-complaint").closest(".field")?.classList.add("invalid"); clientBad = true;
    }
    if (clientBad) { showFormErrors(form, errBox, { message: "Please fix the highlighted fields.", errors: [] }); return; }
    const payload = {
      age: Number(ageRaw), sex: $("#in-sex").value, complaint_lang: $("#in-lang").value,
      complaint_text: complaint,
      history: $$('input[name="history"]:checked', form).map((cb) => cb.value),
      vitals: readVitals(form),
    };
    const vitalErrors = validateVitalRanges(payload.vitals);
    if (vitalErrors.length) {
      showFormErrors(form, errBox, {
        message: "Invalid measurements — one or more vitals are outside the plausible range. Nothing was submitted.",
        errors: vitalErrors,
      });
      return;
    }
    const btn = $("#intake-submit");
    setBtnBusy(btn, true, "Triaging…");
    const res = await api("POST", "/api/patients", payload);
    setBtnBusy(btn, false);
    if (!res.ok) {
      showFormErrors(form, errBox, res.data);
      if (res.status !== 422 && res.data && res.data.message) showToast("Intake rejected", res.data.message, "error");
      return;
    }
    const item = res.data.item;
    closeModal("modal-intake");
    resetIntakeForm();
    showToast(
      `Registered ${item.patient_id} — ${item.label || ""} · P${item.effective_urgency} ${item.effective_label}`,
      `${item.reason || ""}${item.floors && item.floors.raised ? ` (safety floor: ${item.floors.applied.map(ruleLabel).join(", ")})` : ""}`,
      item.effective_urgency <= 2 ? "warn" : "success", 7000,
    );
    if (state.snapshot && state.snapshot.seeding) { /* keep polling */ }
    if (!state.wsConnected) refreshSnapshot();
  }

  // -------- reading modal -------------------------------------------------------
  function openReadingModal(pid) {
    const detail = state.detail;
    if (!detail) return;
    state.readingPatientId = pid;
    const form = $("#reading-form");
    form.reset();
    clearFormErrors(form);
    const readings = detail.readings || [];
    const latest = readings.length ? readings[readings.length - 1] : null;
    fillVitals(form, latest ? latest.vitals : {});
    const it = detail.item || {};
    $("#reading-sub").textContent = latest
      ? `Patient ${it.label || pid} (${pid}) — prefilled from reading #${latest.seq} (${fmtDateTime(latest.received_at)}). Change what was re-measured; blank = missing.`
      : `Patient ${it.label || pid} (${pid}) — no reading yet. Enter at least one measured vital.`;
    openModal("modal-reading");
  }

  async function submitReading(ev) {
    ev.preventDefault();
    const form = $("#reading-form");
    const errBox = $("#reading-errors");
    clearFormErrors(form);
    const pid = state.readingPatientId;
    const vitals = readVitals(form);
    if (!pid) return;
    if (Object.keys(vitals).length === 0) {
      showFormErrors(form, errBox, { message: "Enter at least one vital sign to re-score.", errors: [{ field: "vitals", message: "All vitals are blank." }] });
      return;
    }
    const btn = $("#reading-submit");
    setBtnBusy(btn, true, "Re-scoring…");
    const res = await api("POST", `/api/patients/${encodeURIComponent(pid)}/readings`, { vitals });
    setBtnBusy(btn, false);
    if (!res.ok) { showFormErrors(form, errBox, res.data); return; }
    closeModal("modal-reading");
    const alert = res.data.alert;
    const item = res.data.item || {};
    if (alert) {
      showToast(alert.title || "Re-scored", alert.message || "", alert.severity === "critical" || alert.severity === "warning" ? "warn" : "success", 6500);
      if (alert.severity === "critical" || alert.severity === "warning") showAlertBanner(alert);
    } else {
      showToast(`Re-scored — P${item.effective_urgency} ${item.effective_label || ""}`, item.reason || "", "success", 5000);
    }
    if (!state.wsConnected) await refreshSnapshot();
    if (state.selectedPatientId === pid) loadPatientDetail(pid, { silent: true });
  }

  // -------- override modal ------------------------------------------------------
  function openOverrideModal(pid) {
    const detail = state.detail;
    if (!detail || !detail.item) return;
    state.overridePatientId = pid;
    const it = detail.item;
    const form = $("#override-form");
    form.reset();
    clearFormErrors(form);
    const ctx = $("#override-context");
    clear(ctx);
    ctx.append(
      h("span", {}, h("b", { text: it.label || pid }), ` (${pid})`),
      h("span", { class: `tag tag-${pClass(it.effective_urgency)}`, text: `Now P${it.effective_urgency} ${pLabel(it.effective_urgency)}` }),
      tag(`Machine P${it.machine_urgency} ${pLabel(it.machine_urgency)}`, "tag-gray"),
      tag(`Model suggested P${it.model_suggestion} ${pLabel(it.model_suggestion)}`, "tag-gray"),
    );
    const preselect = it.override ? Number(it.override.new_urgency) : Number(it.effective_urgency);
    const radio = form.querySelector(`input[name="new_urgency"][value="${preselect}"]`);
    if (radio) radio.checked = true;
    $("#override-reason").value = "";
    $("#override-actor").value = "Staff";
    $("#override-pin").checked = Boolean(it.override && it.override.pin_to_top);
    $("#override-sub").textContent = `Staff judgement wins. A reason is mandatory and the model's suggestion (P${it.model_suggestion} ${pLabel(it.model_suggestion)}) is preserved.`;
    openModal("modal-override");
  }

  async function submitOverride(ev) {
    ev.preventDefault();
    const form = $("#override-form");
    const errBox = $("#override-errors");
    clearFormErrors(form);
    const pid = state.overridePatientId;
    if (!pid) return;
    const checked = form.querySelector('input[name="new_urgency"]:checked');
    const reason = $("#override-reason").value.trim();
    let bad = false;
    if (!checked) { showFormErrors(form, errBox, { message: "Choose the new priority.", errors: [{ field: "new_urgency", message: "Select a priority level." }] }); return; }
    if (reason.length < 3) {
      const el = form.querySelector('[data-error-for="reason"]'); if (el) el.textContent = "A reason of at least 3 characters is required.";
      $("#override-reason").closest(".field")?.classList.add("invalid"); bad = true;
    }
    if (bad) { showFormErrors(form, errBox, { message: "A reason is mandatory for every override.", errors: [] }); return; }
    const actor = $("#override-actor").value.trim() || "Staff";
    const payload = { new_urgency: Number(checked.value), reason, pin_to_top: $("#override-pin").checked, actor };
    const btn = $("#override-submit");
    setBtnBusy(btn, true, "Recording…");
    const res = await api("POST", `/api/patients/${encodeURIComponent(pid)}/override`, payload);
    setBtnBusy(btn, false);
    if (!res.ok) { showFormErrors(form, errBox, res.data); return; }
    closeModal("modal-override");
    showToast("Staff override recorded", res.data.notice || "Override appended to the immutable audit log.", "warn", 6500);
    if (!state.wsConnected) await refreshSnapshot();
    if (state.selectedPatientId === pid) loadPatientDetail(pid, { silent: true });
  }

  async function clearOverrideFlow(pid) {
    const ok = window.confirm("Clear the active staff override for this patient? The patient returns to the machine priority and the clear action is appended to the audit log.");
    if (!ok) return;
    const res = await api("POST", `/api/patients/${encodeURIComponent(pid)}/override/clear`, { actor: "Staff", reason: "Override cleared by staff from patient drawer" });
    if (!res.ok) {
      showToast("Could not clear override", res.data.message || "No active override.", "error");
      if (state.selectedPatientId === pid) loadPatientDetail(pid, { silent: true });
      return;
    }
    showToast("Override cleared", res.data.notice || "", "success", 5000);
    if (!state.wsConnected) await refreshSnapshot();
    if (state.selectedPatientId === pid) loadPatientDetail(pid, { silent: true });
  }

  // ------------------------------------------------------------------ surge, brief, demo controls
  async function startSurge() {
    if (!state.snapshot || state.surgeBusy) return;
    state.surgeBusy = true;
    renderSurge();
    const defaults = state.snapshot.simulator_defaults || {};
    const res = await api("POST", "/api/simulate/surge", {
      real_seconds: defaults.real_seconds ?? 40,
      featured_gemini: defaults.featured_gemini ?? 2,
    });
    state.surgeBusy = false;
    if (!res.ok) {
      showToast("Could not start surge", res.data.message || "Surge could not start. Try resetting the demo data.", "error");
      renderSurge();
      return;
    }
    if (state.snapshot) state.snapshot.surge = res.data.surge;
    renderSurge();
    const started = res.data.surge || {};
    const batchNote = started.batch && started.batches_total ? `Batch ${started.batch} of ${started.batches_total} — ` : "";
    showToast("Surge started", `${batchNote}40 synthetic arrivals over 60 simulated minutes, compressed to about 40 seconds. Watch the queue and alerts.`, "info", 4500);
  }

  async function deteriorate(pid) {
    if (pid) {
      const ok = window.confirm("Inject a synthetic worsening reading for this patient? It will be re-scored and may trigger a deterioration alert.");
      if (!ok) return;
    }
    const buttons = [$("#btn-deteriorate")].filter(Boolean);
    buttons.forEach((b) => setBtnBusy(b, true, "Injecting…"));
    const res = await api("POST", "/api/simulate/deteriorate", pid ? { patient_id: pid } : {});
    buttons.forEach((b) => setBtnBusy(b, false));
    if (!res.ok) {
      showToast("Could not inject deterioration", res.data.message || "No eligible patients yet.", "error");
      return;
    }
    const alert = res.data.alert;
    const item = res.data.item || {};
    if (alert) {
      showToast(alert.title || "Deterioration injected", alert.message || "", alert.severity === "critical" ? "error" : "warn", 6500);
      if (alert.severity === "critical" || alert.severity === "warning") showAlertBanner(alert);
    } else {
      showToast("Deterioration injected", `${item.label || ""} re-scored to P${item.effective_urgency} ${item.effective_label || ""}.`, "warn", 5500);
    }
    if (!state.wsConnected) await refreshSnapshot();
    if (state.selectedPatientId === item.patient_id) loadPatientDetail(item.patient_id, { silent: true });
  }

  async function toggleOutage(down) {
    const toggle = $("#toggle-outage");
    if (toggle) toggle.disabled = true;
    const res = await api("POST", "/api/system/gemini-outage", { down: Boolean(down) });
    if (toggle) toggle.disabled = false;
    if (!res.ok) {
      if (toggle) toggle.checked = !down;
      showToast("Could not change outage mode", res.data.message || "", "error");
      return;
    }
    if (state.snapshot) {
      state.snapshot.mode = res.data.mode;
      state.snapshot.llm_force_down = Boolean(res.data.llm_force_down);
    }
    syncOutageToggle();
    renderMode();
    renderStats();
    showToast(
      down ? "Simulated Gemini outage ON" : "Simulated Gemini outage OFF",
      down ? "Next live intake uses the local NLP fallback and deterministic templates; the DEGRADED MODE banner is shown and flagged in the score + audit log." : "Live Gemini calls are enabled again for the next intake.",
      down ? "warn" : "success", 5200,
    );
  }

  async function resetDemo() {
    const ok = window.confirm("Reset demo data?\n\nThis wipes all synthetic patients, scores, overrides, alerts and the audit chain, then reseeds the 8 demo patients. Only available while DEMO_MODE=true.");
    if (!ok) return;
    const btn = $("#btn-reset");
    setBtnBusy(btn, true, "Resetting…");
    const res = await api("POST", "/api/simulate/reset");
    setBtnBusy(btn, false);
    if (!res.ok) { showToast("Reset failed", res.data.message || "", "error"); return; }
    state.filter = "all";
    state.brief = null;
    $("#brief-output")?.classList.add("hidden");
    hideAlertBanner();
    closeDrawer();
    $(".modal-backdrop:not(.hidden)") && $$(".modal-backdrop").forEach((m) => m.classList.add("hidden"));
    applySnapshot(res.data);
    showToast("Demo reset", "Synthetic data wiped; a fresh audit chain started and the 8 demo patients are being re-triaged.", "success", 5500);
  }

  async function generateBrief() {
    const btn = $("#btn-brief");
    setBtnBusy(btn, true, "Drafting…");
    const res = await api("POST", "/api/brief");
    setBtnBusy(btn, false);
    if (!res.ok) { showToast("Could not generate brief", res.data.message || "", "error"); return; }
    state.brief = res.data;
    renderBrief(res.data);
  }

  function renderBrief(b) {
    const box = $("#brief-output");
    clear(box);
    const degraded = Boolean(b.degraded);
    const sourceCls = b.source === "gemini" ? "tag-green" : b.source === "template_local" ? (degraded ? "tag-amber" : "tag-gray") : b.source === "template_guardrail_fallback" ? "tag-amber" : "tag-amber";
    const meta = [
      tag(sourceLabel(b.source), sourceCls),
      tag(b.degraded ? "degraded / fallback" : "grounded", b.degraded ? "tag-amber" : "tag-green"),
    ];
    if (typeof b.latency_ms === "number") meta.push(tag(`Gemini ${Math.round(b.latency_ms)} ms`, "tag-gray"));
    if (b.guardrail && b.guardrail.checked) meta.push(tag(b.guardrail.passed ? "guardrail passed" : "guardrail rejected draft", b.guardrail.passed ? "tag-green" : "tag-amber"));
    meta.push(tag(`generated ${fmtTime(b.generated_at)}`, "tag-gray"));

    const f = b.facts || {};
    const bp = f.by_priority || {};
    const facts = h("div", { class: "brief-facts" },
      chip(`In queue ${f.queue_total ?? 0}`),
      ...["P1", "P2", "P3", "P4", "P5"].map((k) => chip(`${k} ${bp[k] ?? 0}`)),
      chip(`worsening ${f.with_worsening_trend ?? 0}`),
      chip(`overrides ${f.staff_overrides_active ?? 0}`),
      chip(`missing core ${f.with_core_vitals_missing ?? 0}`),
    );
    box.append(h("div", { class: "brief-text", text: b.summary || "" }), h("div", { class: "brief-meta" }, meta), facts);
    if (b.guardrail && !b.guardrail.passed && (b.guardrail.violations || []).length) {
      box.append(h("div", { class: "small", style: "color:var(--warn);font-weight:600", text: `Rejected Gemini draft (${b.guardrail.violations.join("; ")}). Deterministic brief used instead.` }));
    }
    if (degraded && (b.degraded_reasons || []).length) {
      box.append(h("div", { class: "small muted", text: (b.degraded_reasons || []).map(degradedLabel).join(" · ") }));
    }
    box.classList.remove("hidden");
  }

  // ------------------------------------------------------------------ audit modal
  function openAudit() {
    openModal("modal-audit");
    loadAudit();
  }

  function renderAuditChain(chain) {
    const box = $("#audit-chain");
    if (!box) return;
    if (!chain) { box.className = "chain-box"; box.textContent = "Chain status unavailable."; return; }
    clear(box);
    if (chain.ok) {
      box.className = "chain-box ok";
      box.append(
        h("div", { text: `✓ Audit chain intact — ${chain.entries} entries verified (${chain.checked ?? chain.entries} checked)` }),
        h("div", { class: "small" }, "Head hash: ", h("span", { class: "mono", text: chain.head_hash || "—" })),
      );
    } else {
      box.className = "chain-box bad";
      const err = chain.error || {};
      box.append(
        h("div", { text: `✕ Audit chain verification FAILED at entry ${err.audit_id ?? "?"} (${chain.checked ?? "?"} of ${chain.entries ?? "?"} verified)` }),
        h("div", { class: "small", text: `${err.reason || "tamper detected"}: ${err.detail || ""} ${err.event_id ? "(" + err.event_id + ")" : ""}` }),
      );
    }
  }

  function renderAuditTable(data) {
    const tbody = $("#audit-tbody");
    if (!tbody) return;
    const entries = (data && data.entries) || [];
    if (!entries.length) {
      tbody.replaceChildren(h("tr", {}, h("td", { colspan: "7", class: "muted", text: "No audit entries match this filter." })));
      return;
    }
    tbody.replaceChildren(...entries.map((e) => h("tr", { class: `type-${e.event_type}` },
      h("td", { class: "id-cell", text: e.event_id }),
      h("td", { class: "num", title: e.ts || "", text: fmtDateTime(e.ts) }),
      h("td", {}, h("span", { class: "ev-type", text: e.event_type })),
      h("td", { class: "id-cell", text: e.patient_id || "—" }),
      h("td", { text: e.actor || "—" }),
      h("td", { text: e.summary || "" }),
      h("td", { class: "hash-cell", title: `entry_hash: ${e.entry_hash || ""}\nprev_hash: ${e.prev_hash || ""}`, text: `${String(e.entry_hash || "").slice(0, 14)}…` }),
    )));
  }

  async function loadAudit() {
    const chainBox = $("#audit-chain");
    if (chainBox) { chainBox.className = "chain-box"; chainBox.textContent = "Verifying audit chain…"; }
    const params = new URLSearchParams({ limit: "300", verify: "true" });
    if (state.auditFilter) params.set("event_type", state.auditFilter);
    const res = await api("GET", `/api/audit?${params.toString()}`);
    if (!res.ok) {
      if (chainBox) { chainBox.className = "chain-box bad"; chainBox.textContent = res.data.message || "Could not load audit log."; }
      return;
    }
    state.audit = res.data;
    renderAuditChain(res.data.chain);
    renderAuditTable(res.data);
  }

  async function verifyAudit() {
    const btn = $("#audit-verify-btn");
    setBtnBusy(btn, true, "Verifying…");
    const res = await api("GET", "/api/audit/verify");
    setBtnBusy(btn, false);
    if (!res.ok) { showToast("Verification failed", res.data.message || "", "error"); return; }
    renderAuditChain(res.data);
    if (res.data.ok) showToast("Audit chain intact", `${res.data.entries} entries verified; head ${String(res.data.head_hash || "").slice(0, 16)}…`, "success", 4500);
    else showToast("Audit chain FAILED verification", (res.data.error && res.data.error.detail) || "Tampering detected.", "error", 7000);
  }

  // ------------------------------------------------------------------ event wiring
  function bindEvents() {
    // modals / drawers close controls
    document.addEventListener("click", (ev) => {
      const closer = ev.target.closest("[data-close-modal]");
      if (closer) {
        const m = closer.closest(".modal-backdrop");
        if (m) m.classList.add("hidden");
      }
      if (ev.target.classList && ev.target.classList.contains("modal-backdrop")) ev.target.classList.add("hidden");
    });
    $("#drawer-close").addEventListener("click", closeDrawer);
    $("#drawer-backdrop").addEventListener("click", (ev) => { if (ev.target === $("#drawer-backdrop")) closeDrawer(); });
    document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") closeTopLayer(); });

    // top bar + queue actions
    $("#btn-audit").addEventListener("click", openAudit);
    $("#btn-new-intake").addEventListener("click", () => { resetIntakeForm(); openModal("modal-intake"); });
    $$("[data-open-intake]").forEach((b) => b.addEventListener("click", () => { resetIntakeForm(); openModal("modal-intake"); }));
    $("#btn-refresh").addEventListener("click", async () => {
      const btn = $("#btn-refresh");
      setBtnBusy(btn, true, "…");
      const res = await refreshSnapshot();
      setBtnBusy(btn, false);
      showToast("Board refreshed", res.ok ? `Snapshot ${res.data.queue_version ? "v" + res.data.queue_version : ""} loaded.` : "Could not reach server.", res.ok ? "info" : "error", 2500);
    });

    // alerts feed
    $("#alert-banner").addEventListener("click", () => {
      const pid = $("#alert-banner").dataset.patient;
      hideAlertBanner();
      if (pid) openPatient(pid);
    });

    // forms
    $("#intake-form").addEventListener("submit", submitIntake);
    $("#reading-form").addEventListener("submit", submitReading);
    $("#override-form").addEventListener("submit", submitOverride);
    $$("#intake-form [data-example]").forEach((b) => b.addEventListener("click", () => applyExample(b.dataset.example)));

    // side panel actions
    $("#btn-surge").addEventListener("click", startSurge);
    $("#btn-brief").addEventListener("click", generateBrief);
    $("#btn-deteriorate").addEventListener("click", () => deteriorate(null));
    $("#btn-reset").addEventListener("click", resetDemo);
    $("#toggle-outage").addEventListener("change", (ev) => toggleOutage(ev.target.checked));

    // audit modal
    $("#audit-verify-btn").addEventListener("click", verifyAudit);
    $("#audit-refresh-btn").addEventListener("click", loadAudit);
    $("#audit-type-filter").addEventListener("change", (ev) => { state.auditFilter = ev.target.value; loadAudit(); });

    // proofread field clearing on input
    document.addEventListener("input", (ev) => {
      const t = ev.target;
      if (t && t.closest) {
        const field = t.closest(".field");
        if (field) field.classList.remove("invalid");
      }
    });
  }

  // ------------------------------------------------------------------ boot
  function boot() {
    bindEvents();
    refreshSnapshot();
    connectWS();
    // keep "x min wait" chips reasonably fresh without hammering the server
    setInterval(() => { if (state.snapshot) renderQueue(); }, 60000);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
