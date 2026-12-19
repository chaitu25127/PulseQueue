/* Model card page renderer — DOM nodes + textContent only. */
(() => {
  "use strict";
  const $ = (sel, root = document) => root.querySelector(sel);

  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = String(v);
        else if (k === "dataset") Object.assign(node.dataset, v);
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
  function pill(text) { return h("span", { class: "pill", text }); }
  const pct = (x) => (typeof x === "number" && Number.isFinite(x) ? `${(x * 100).toFixed(1)}%` : "—");
  const pct2 = (x) => (typeof x === "number" && Number.isFinite(x) ? `${(x * 100).toFixed(2)}%` : "—");
  const num = (x, d = 3) => (typeof x === "number" && Number.isFinite(x) ? x.toFixed(d) : "—");

  function comp(title, value, detail) {
    return h("div", { class: "mc-comp" },
      h("div", { class: "t", text: title }),
      h("div", { class: "v", text: value || "—" }),
      detail ? h("div", { class: "d", text: detail }) : null,
    );
  }

  function render(mc) {
    const c = mc.components || {};
    const urg = c.urgency_model || {};
    const rules = c.safety_rules || {};
    const llm = c.llm || {};
    const ret = c.retrieval || {};
    const metrics = mc.metrics || {};
    const test = metrics.test || {};
    const ds = metrics.dataset || {};

    $("#mc-lead").textContent =
      `${mc.app?.name || "PulseQueue"} ${mc.app?.version || ""} is a research prototype for a hospital casualty-desk queue. ` +
      "It ranks synthetic patients for attention using a calibrated gradient-boosted model plus deterministic clinical safety floors, " +
      "then explains each priority with grounded evidence. Gemini structures text and refines explanations — it never ranks, diagnoses or prescribes.";
    const pills = $("#mc-version-pills");
    clear(pills);
    [pill(`urgency model ${urg.version || "—"}`), pill(`features ${urg.feature_version || "—"}`), pill(`rules ${rules.version || "—"}`),
     pill(`scorer ${urg.scorer_kind || "—"}`), pill(`LLM ${llm.model || "Gemini"}`), pill(`generated ${metrics.generated_at ? String(metrics.generated_at).slice(0, 10) : "—"}`)]
      .forEach((p) => pills.append(p));

    const intended = $("#mc-intended"); clear(intended);
    (mc.intended_use || []).forEach((t) => intended.append(h("li", { text: t })));
    const notfor = $("#mc-notfor"); clear(notfor);
    (mc.not_for || []).forEach((t) => notfor.append(h("li", { text: t })));

    // metrics table
    const rows = [
      ["Selected scorer — raw HGB argmax", test.selected_scorer_argmax, ""],
      ["Sigmoid-calibrated HGB argmax (not selected)", test.sigmoid_calibrated_argmax, ""],
      ["ML with cost-sensitive policy only", test.cost_policy_ml_only, ""],
      ["Full system — ML policy + safety floors", test.system_with_safety_floors, "highlight"],
      ["NEWS2-only rule baseline", metrics.baseline_news2_only, "baseline"],
    ];
    const tb = $("#mc-metrics tbody"); clear(tb);
    for (const [name, m, cls] of rows) {
      if (!m) continue;
      const underCls = m.under_triage_rate <= 0.05 ? "good" : m.under_triage_rate >= 0.2 ? "bad" : "";
      tb.append(h("tr", { class: cls },
        h("td", { class: "rowlabel", text: name }),
        h("td", { text: num(m.accuracy, 3) }),
        h("td", { class: underCls, text: pct2(m.under_triage_rate) }),
        h("td", { class: m.severe_under_triage_rate <= 0.001 ? "good" : "", text: pct2(m.severe_under_triage_rate) }),
        h("td", { text: pct2(m.over_triage_rate) }),
        h("td", { text: m.ece_top_label !== undefined ? num(m.ece_top_label, 4) : "n/a" }),
      ));
    }
    const floorsRaised = test.floors_raised_fraction;
    $("#mc-calibration").textContent =
      `Scorer selection: ${metrics.model?.scorer_selection_note || "raw HGB kept"}. ` +
      `On the 3,000 synthetic holdout the full system raised priority via a safety floor for ${pct(floorsRaised)} of patients; ` +
      "that is why accuracy drops versus the raw classifier while under-triage falls. This trade-off is intentional.";

    const sel = metrics.policy_selection || {};
    const pol = sel.selected || urg.policy || {};
    $("#mc-policy").textContent =
      `Cost-sensitive decision policy: under-triage cost ${pol.under_cost ?? "—"}, critical under-triage cost ${pol.critical_under_cost ?? "—"}, over-triage cost ${pol.over_cost ?? "—"}. ` +
      `Selected on the ${metrics.dataset?.split_sizes?.calibration ?? "calibration"} encounter calibration split by the rule: ${sel.selection_rule || "smallest over-triage meeting under-triage targets"}. ` +
      `Training data: ${ds.n_total ?? "?"} synthetic encounters (train ${metrics.dataset?.split_sizes?.train ?? "?"} / calibration ${metrics.dataset?.split_sizes?.calibration ?? "?"} / test ${metrics.dataset?.split_sizes?.test ?? "?"}), missingness rate ${ds.missing_rate_per_vital ?? "?"}, sparse intakes ${ds.sparse_intake_rate ?? "?"}, latent noise SD ${ds.latent_noise_sd ?? "?"}.`;

    // stress table
    const stress = metrics.missing_data_stress || {};
    const stb = $("#mc-stress tbody"); clear(stb);
    const stressLabels = {
      mask_spo2_rr: "Mask SpO₂ + respiratory rate",
      mask_random_40: "Mask 40% of vitals at random",
    };
    for (const [key, s] of Object.entries(stress)) {
      const label = stressLabels[key] || key.replace(/_/g, " ");
      const cell = (m) => (m ? pct2(m.under_triage_rate) : "—");
      stb.append(h("tr", {},
        h("td", { class: "rowlabel", text: label }),
        h("td", { text: cell(s.policy_only) }),
        h("td", { class: "good", text: cell(s.system_with_floors) }),
        h("td", { class: "bad", text: cell(s.baseline_news2_only) }),
      ));
    }

    // floors
    $("#mc-rules-version").textContent =
      `Rules version ${rules.version || "—"}. Floors can only raise priority; they never lower it. ${rules.note || ""}`;
    const fl = $("#mc-floors"); clear(fl);
    const floorLabels = {
      red_flag_single: "Single red flag", red_flag_multiple: "Multiple red flags",
      red_flag_plus_critical_vital: "Red flag + critical vital", critical_vital: "Critical vital",
      multiple_critical_vitals: "Multiple critical vitals", news2_critical: "NEWS2 critical (≥9)",
      news2_high: "NEWS2 high (≥7)", qsofa_positive: "qSOFA positive (≥2)",
      missing_core_vitals: "≥3 of 5 core vitals missing", missing_key_vital: "SpO₂ or RR missing",
    };
    const floors = rules.floors || {};
    for (const [k, lv] of Object.entries(floors)) {
      fl.append(h("div", { class: "mc-floor" }, h("span", { text: floorLabels[k] || k.replace(/_/g, " ") }), h("span", { class: "lv", text: `floor ≥ P${lv}` })));
    }

    // components
    const comps = $("#mc-components"); clear(comps);
    comps.append(
      comp("Urgency model", `${urg.version || "—"} · ${urg.scorer_kind || "—"}`, urg.type || ""),
      comp("Safety rules", rules.version || "—", `${Object.keys(floors).length} deterministic floors; trend + missing-data rules`),
      comp("Local complaint NLP", c.local_complaint_nlp?.version || "—", c.local_complaint_nlp?.type || ""),
      comp("LLM (Google Gemini)", llm.model || "—", `Used for: ${(llm.used_for || []).join("; ")}. Never for: ${(llm.never_used_for || []).join(", ")}.`),
      comp("Retrieval", ret.backend || "—", `vector channel: ${ret.vector_channel || "—"} · dense requested: ${ret.dense_requested || "—"} · chunks: ${ret.chunks ?? "?"} from ${ret.docs ?? "?"} docs · KG ${ret.kg_version || "—"} (${ret.kg_nodes ?? "?"} nodes)${ret.degraded ? " · DEGRADED" : ""}`),
      comp("Prompt versions", Object.entries(llm.prompt_versions || {}).map(([k, v]) => `${k}:${v}`).join(" · "), "Versioned prompts, strict Pydantic JSON schemas, numeric + citation guardrails."),
    );

    const nlp = mc.complaint_nlp_metrics;
    const nlpBox = $("#mc-nlp"); clear(nlpBox);
    if (nlp) {
      nlpBox.append(
        h("div", {}, h("b", { text: `${nlp.model_version || "complaint-nlp"} (${nlp.lexicon_version || "lexicon"}) ` }),
          `Holdout accuracy ${num(nlp.holdout_accuracy, 3)}, macro-F1 ${num(nlp.holdout_macro_f1, 3)} on ${nlp.n_test ?? "?"} synthetic test complaints (trained on ${nlp.n_train ?? "?"}).`),
        h("div", { style: "margin-top:5px" },
          "Honest caveat: complaints are generated from the same synthetic lexicon family, so near-perfect scores measure pipeline consistency, not real-world clinical language understanding."),
      );
    } else {
      nlpBox.textContent = "Complaint NLP metrics file not found.";
    }

    // limitations
    const lim = $("#mc-limits"); clear(lim);
    (mc.limitations || []).forEach((t) => lim.append(h("li", { text: t })));

    // runtime
    const rt = $("#mc-runtime"); clear(rt);
    const mode = mc.runtime?.mode || {};
    const gem = mode.gemini || {};
    rt.append(
      comp("Degraded mode", mode.degraded ? "ACTIVE" : "not active", (mode.reasons || []).join(", ") || "all dependencies healthy"),
      comp("Gemini", `${gem.state || "unknown"}`, `enabled: ${gem.enabled} · model: ${gem.model || "—"} · successes ${gem.success_count ?? 0} / failures ${gem.failure_count ?? 0}${gem.last_latency_ms ? " · last latency " + gem.last_latency_ms + " ms" : ""}`),
      comp("Tracing", mc.runtime?.trace_mirror || "logs/traces.jsonl", `Langfuse: ${mc.runtime?.langfuse || "not_configured"} (optional; local JSONL trace mirror always on)`),
    );
  }

  async function boot() {
    try {
      const res = await fetch("/api/model-card", { headers: { Accept: "application/json" } });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const mc = await res.json();
      render(mc);
    } catch (err) {
      const box = $("#mc-load-error");
      box.textContent = `Could not load /api/model-card (${err.message}). Run the app server and open this page from the same origin.`;
      box.classList.remove("hidden");
      $("#mc-lead").textContent = "Model card unavailable — the API did not respond.";
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
