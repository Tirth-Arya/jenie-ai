(() => {
  "use strict";

  let activeView = "home";
  let selectedFiles = [];
  let chatHistory = [];
  let lastQueuedIds = [];
  let planCache = new Map();
  let planProgress = {};
  let expandedPlans = new Set();
  let cmdIndex = 0;

  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeMarkdown(text) {
    return esc(text)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\n/g, "<br>");
  }

  function safeUrl(url) {
    try {
      const u = new URL(url);
      return u.protocol === "http:" || u.protocol === "https:" ? u.href : null;
    } catch {
      return null;
    }
  }

  function toast(message, kind = "ok") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = message;
    $("#toast-container").appendChild(el);
    setTimeout(() => el.remove(), 3600);
  }

  async function api(path, options = {}) {
    let res;
    try {
      res = await fetch(path, options);
    } catch {
      throw new Error(
        "Cannot reach Jenie's local server. Keep 'python -m jenie app' running in PowerShell and open http://127.0.0.1:8420."
      );
    }
    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }
    if (!res.ok) {
      const detail = data?.detail || `HTTP ${res.status}`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  function updateGreeting() {
    const now = new Date();
    const hour = now.getHours();
    let salutation = "Good evening";
    if (hour >= 5 && hour < 12) salutation = "Good morning";
    else if (hour >= 12 && hour < 17) salutation = "Good afternoon";

    $("#home-greeting").innerHTML = `${salutation}, <em>Arya</em>.`;
    $("#home-date-kicker").textContent = now
      .toLocaleDateString(undefined, { weekday: "long", month: "long", day: "numeric" })
      .toUpperCase();
  }

  // ------------------------------------------------------------------
  // Navigation
  // ------------------------------------------------------------------
  function switchView(name) {
    activeView = name;
    $("#status-popover").classList.add("hidden");
    $$(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));

    if (name === "home") {
      updateGreeting();
      loadHealth();
      loadConversations();
    } else if (name === "tasks") {
      loadToday();
      loadTasks();
    } else if (name === "queue") {
      loadApprovals();
      loadMemoryAndLogs();
    }
  }

  // ------------------------------------------------------------------
  // Runtime Status & Queue Badge
  // ------------------------------------------------------------------
  async function loadHealth() {
    try {
      const h = await api("/api/health");
      const ok = h.nebius_configured;
      $("#dot-runtime").className = `dot ${ok ? "ok" : "warn"}`;
      $("#status-short").textContent = ok ? "live" : "setup";
      $("#dot-nebius").className = `dot ${h.nebius_configured ? "ok" : "warn"}`;
      $("#dot-tavily").className = `dot ${h.tavily_configured ? "ok" : "warn"}`;
      $("#pop-nebius-key").textContent = h.nebius_key_preview;
      $("#pop-tavily-key").textContent = h.tavily_key_preview;
      $("#pop-model").textContent = h.model;
      $("#pop-version").textContent = `v${h.version}`;

      const badge = $("#queue-badge");
      if (h.pending_approvals > 0) {
        badge.textContent = String(h.pending_approvals);
        badge.classList.remove("hidden");
      } else {
        badge.classList.add("hidden");
      }

      const ts = h.tasks_summary || {};
      const activeCount = (ts.pending || 0) + (ts.in_progress || 0);
      const pillsEl = $("#home-summary-pills");
      if (pillsEl) {
        const pills = [
          `<button class="stat-pill" data-jump="tasks">${activeCount} active task${activeCount === 1 ? "" : "s"}</button>`,
        ];
        if (ts.overdue > 0) {
          pills.push(`<button class="stat-pill" data-jump="tasks" style="color:var(--danger);border-color:rgba(229,122,138,0.3);">${ts.overdue} overdue</button>`);
        } else if (ts.due_today > 0) {
          pills.push(`<button class="stat-pill" data-jump="tasks">${ts.due_today} due today</button>`);
        }
        if (h.pending_approvals > 0) {
          pills.push(`<button class="stat-pill" data-jump="queue">${h.pending_approvals} waiting in queue</button>`);
        }
        pillsEl.innerHTML = pills.join("");
        $$("[data-jump]").forEach((btn) =>
          btn.addEventListener("click", () => switchView(btn.dataset.jump))
        );
      }
    } catch (err) {
      $("#dot-runtime").className = "dot warn";
      $("#status-short").textContent = "offline";
      toast(err.message, "error");
    }
  }

  function renderCollisionsHtml(warnings) {
    if (!warnings || !warnings.length) return "";
    return warnings
      .map(
        (w) =>
          `<div style="margin-bottom:4px;"><strong>${esc(w.headline)}:</strong> ${esc((w.task_titles || []).join(", "))} <span class="muted">— ${esc(w.advice)}</span></div>`
      )
      .join("");
  }

  // ------------------------------------------------------------------
  // View 2: Capture (Multi-Image / PDF + Inline Edit Before Approve)
  // ------------------------------------------------------------------
  function addSelectedFiles(fileList) {
    const incoming = Array.from(fileList || []);
    for (const file of incoming) {
      if (selectedFiles.length >= 5) {
        toast("Maximum 5 files per batch.", "error");
        break;
      }
      selectedFiles.push(file);
    }
    renderPreviewStrip();
  }

  function renderPreviewStrip() {
    const wrap = $("#preview-wrap");
    const strip = $("#preview-strip");
    if (!selectedFiles.length) {
      wrap.classList.add("hidden");
      strip.innerHTML = "";
      $("#preview-name").textContent = "";
      return;
    }

    const totalKb = selectedFiles.reduce((acc, f) => acc + f.size, 0) / 1024;
    $("#preview-name").textContent = `${selectedFiles.length} file${selectedFiles.length === 1 ? "" : "s"} · ${totalKb.toFixed(0)} KB`;
    $("#btn-analyze").textContent = selectedFiles.length > 1 ? `Extract from ${selectedFiles.length} files` : "Extract tasks";
    wrap.classList.remove("hidden");

    strip.innerHTML = selectedFiles
      .map((f, idx) => {
        const isPdf = f.name.toLowerCase().endsWith(".pdf") || f.type === "application/pdf";
        return `
          <div class="thumb-tile" data-thumb-idx="${idx}">
            ${isPdf ? `<div class="thumb-pdf">PDF</div>` : `<img id="thumb-img-${idx}" alt="${esc(f.name)}" />`}
            <div class="thumb-name">${esc(f.name)}</div>
            <button class="thumb-remove" data-rm-file="${idx}" title="Remove">×</button>
          </div>
        `;
      })
      .join("");

    selectedFiles.forEach((f, idx) => {
      if (!f.name.toLowerCase().endsWith(".pdf") && f.type !== "application/pdf") {
        const reader = new FileReader();
        reader.onload = (e) => {
          const img = $(`#thumb-img-${idx}`);
          if (img) img.src = e.target.result;
        };
        reader.readAsDataURL(f);
      }
    });

    $$("[data-rm-file]").forEach((btn) =>
      btn.addEventListener("click", () => {
        selectedFiles.splice(Number(btn.dataset.rmFile), 1);
        renderPreviewStrip();
      })
    );
  }

  function renderExtraction(payload) {
    const ext = payload.extraction;
    const queued = payload.queued_approvals || [];
    const dups = payload.skipped_duplicates || [];
    const collisions = payload.workload_warnings || [];

    const approvalByTitle = new Map();
    queued.forEach((log) => {
      const t = log.action_data?.title;
      if (t) approvalByTitle.set(t, log.id);
    });
    lastQueuedIds = queued.map((q) => q.id);

    $("#extract-empty").classList.add("hidden");
    $("#extract-result").classList.remove("hidden");

    const lat = ext.latency_ms ? `${(ext.latency_ms / 1000).toFixed(1)}s` : "";
    const fileTag = ext.files_analyzed > 1 ? `${ext.files_analyzed} pages/files` : ext.source_type;
    $("#extract-provenance").textContent = [fileTag, lat].filter(Boolean).join(" · ");
    $("#btn-approve-extracted").classList.toggle("hidden", lastQueuedIds.length === 0);

    $("#extract-summary").textContent = ext.summary || "Extraction finished.";

    const colEl = $("#extract-collisions");
    if (collisions.length) {
      colEl.innerHTML = renderCollisionsHtml(collisions);
      colEl.classList.remove("hidden");
    } else {
      colEl.classList.add("hidden");
    }

    const warnEl = $("#extract-warnings");
    if (ext.missing_or_uncertain?.length) {
      warnEl.innerHTML =
        `<strong>Flagged for review (edit inline before approving):</strong> ` +
        ext.missing_or_uncertain.map((w) => esc(w)).join(" · ");
      warnEl.classList.remove("hidden");
    } else {
      warnEl.classList.add("hidden");
    }

    const dupEl = $("#extract-dups");
    if (dups.length) {
      dupEl.textContent = `Skipped duplicate(s): ${dups.join(", ")}`;
      dupEl.classList.remove("hidden");
    } else {
      dupEl.classList.add("hidden");
    }

    const itemsEl = $("#extract-items");
    if (!ext.items.length) {
      itemsEl.innerHTML = `<div class="empty-minimal">No actionable tasks detected.</div>`;
    } else {
      itemsEl.innerHTML = ext.items
        .map((item) => {
          const logId = approvalByTitle.get(item.title);
          const needsDate = !item.deadline && (item.uncertain || item.raw_deadline_text);

          if (!logId) {
            return `
              <div class="item-card">
                <div class="item-head">
                  <span class="item-title">${esc(item.title)}</span>
                  <span class="tag">Already in SQLite</span>
                </div>
                <div class="mono muted">${esc(item.deadline || "No date")} · ${esc(item.priority)} · ${esc(item.category)}</div>
              </div>
            `;
          }

          return `
            <div class="item-card" data-extract-card="${logId}">
              <div class="item-head">
                <input class="inline-title" data-edit-title="${logId}" type="text" value="${esc(item.title)}" aria-label="Task title" />
                <div class="row gap-xs" data-inline-wrap="${logId}">
                  <button class="btn btn-plum btn-xs" data-inline-approve="${logId}">Approve</button>
                  <button class="btn btn-ghost btn-xs" data-inline-reject="${logId}">Dismiss</button>
                </div>
              </div>
              <div class="inline-edit-row">
                <input
                  class="field field-xs ${needsDate ? "field-warn" : ""}"
                  data-edit-date="${logId}"
                  type="date"
                  value="${esc(item.deadline || "")}"
                  title="${needsDate ? `Unresolved: ${esc(item.raw_deadline_text || "TBD")} — pick a date` : "Deadline"}"
                />
                <select class="field field-xs" data-edit-priority="${logId}">
                  <option value="high" ${item.priority === "high" ? "selected" : ""}>high</option>
                  <option value="medium" ${item.priority === "medium" ? "selected" : ""}>medium</option>
                  <option value="low" ${item.priority === "low" ? "selected" : ""}>low</option>
                </select>
                <select class="field field-xs" data-edit-category="${logId}">
                  <option value="study" ${item.category === "study" ? "selected" : ""}>study</option>
                  <option value="project" ${item.category === "project" ? "selected" : ""}>project</option>
                  <option value="work" ${item.category === "work" ? "selected" : ""}>work</option>
                  <option value="personal" ${item.category === "personal" ? "selected" : ""}>personal</option>
                  <option value="other" ${item.category === "other" ? "selected" : ""}>other</option>
                </select>
                <span class="tag">${Math.round((item.confidence || 0) * 100)}%</span>
                ${needsDate ? `<span class="tag tag-warn">was: ${esc(item.raw_deadline_text || "TBD")}</span>` : ""}
              </div>
              ${item.description ? `<div class="small muted">${esc(item.description)}</div>` : ""}
            </div>
          `;
        })
        .join("");

      $$("[data-inline-approve]").forEach((btn) =>
        btn.addEventListener("click", () => handleInlineDecision(Number(btn.dataset.inlineApprove), "approve"))
      );
      $$("[data-inline-reject]").forEach((btn) =>
        btn.addEventListener("click", () => handleInlineDecision(Number(btn.dataset.inlineReject), "reject"))
      );
    }

    $("#extract-raw").textContent =
      `sha256: ${ext.source_hash || "n/a"}\n\n${ext.extracted_text || "(none)"}`;
  }

  function collectInlineOverrides(logId) {
    const titleEl = document.querySelector(`[data-edit-title="${logId}"]`);
    const dateEl = document.querySelector(`[data-edit-date="${logId}"]`);
    const priEl = document.querySelector(`[data-edit-priority="${logId}"]`);
    const catEl = document.querySelector(`[data-edit-category="${logId}"]`);
    if (!titleEl) return null;
    return {
      title: titleEl.value.trim() || undefined,
      due_date: dateEl && dateEl.value ? dateEl.value : null,
      clear_due_date: Boolean(dateEl && !dateEl.value),
      priority: priEl ? priEl.value : undefined,
      category: catEl ? catEl.value : undefined,
    };
  }

  async function handleInlineDecision(logId, action) {
    try {
      const fetchOpts = { method: "POST" };
      if (action === "approve") {
        const overrides = collectInlineOverrides(logId);
        if (overrides) {
          fetchOpts.headers = { "Content-Type": "application/json" };
          fetchOpts.body = JSON.stringify(overrides);
        }
      }
      const res = await api(`/api/approvals/${logId}/${action}`, fetchOpts);
      const wrap = document.querySelector(`[data-inline-wrap="${logId}"]`);
      if (wrap) {
        const savedTaskId = res.data?.id;
        if (action === "approve" && savedTaskId) {
          wrap.innerHTML = `
            <span class="tag tag-ok">Saved #${savedTaskId}</span>
            <button class="btn btn-subtle btn-xs" data-jump-plan="${savedTaskId}">Build plan →</button>
          `;
          wrap.querySelector(`[data-jump-plan="${savedTaskId}"]`).addEventListener("click", () => {
            switchView("tasks");
            setTimeout(() => openOrBuildPlan(savedTaskId), 120);
          });
        } else {
          wrap.innerHTML =
            action === "approve"
              ? `<span class="tag tag-ok">Saved</span>`
              : `<span class="tag">Dismissed</span>`;
        }
      }
      lastQueuedIds = lastQueuedIds.filter((id) => id !== logId);
      $("#btn-approve-extracted").classList.toggle("hidden", lastQueuedIds.length === 0);
      await loadHealth();
      toast(res.message || (action === "approve" ? "Saved to tasks." : "Dismissed."));
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function runImageAnalysis(endpoint, fetchOpts, labelText) {
    $("#capture-loading-text").textContent = labelText || "Reading with Nemotron 3.5 Super VL…";
    $("#capture-loading").classList.remove("hidden");
    $("#btn-analyze").disabled = true;
    $("#btn-demo-sample").disabled = true;
    try {
      const payload = await api(endpoint, fetchOpts);
      renderExtraction(payload);
      await loadHealth();
      if (!$("#trace-drawer").classList.contains("hidden")) loadTraces();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      $("#capture-loading").classList.add("hidden");
      $("#btn-analyze").disabled = false;
      $("#btn-demo-sample").disabled = false;
    }
  }

  // ------------------------------------------------------------------
  // View 3: Tasks + Daily Briefing + Collisions + Chained Action Plans
  // ------------------------------------------------------------------
  async function loadToday() {
    const useAi = $("#brief-ai-toggle").checked;
    try {
      const [brief, s] = await Promise.all([
        api(`/api/today?ai=${useAi ? "true" : "false"}`),
        api("/api/tasks/summary"),
      ]);
      $("#brief-date").textContent = `${brief.date} · ${brief.ai_enhanced ? "NEMOTRON BRIEF" : "LOCAL BRIEF"}`;
      $("#brief-suggestion").textContent = brief.suggestion;
      $("#today-stats").innerHTML = `
        <div class="metric"><span class="metric-num danger">${s.overdue}</span><span class="metric-label">overdue</span></div>
        <div class="metric"><span class="metric-num rose">${s.due_today}</span><span class="metric-label">today</span></div>
        <div class="metric"><span class="metric-num">${s.upcoming_7d}</span><span class="metric-label">next 7d</span></div>
        <div class="metric"><span class="metric-num">${s.pending + s.in_progress}</span><span class="metric-label">active</span></div>
        <div class="metric"><span class="metric-num ok">${s.completed}</span><span class="metric-label">done</span></div>
      `;

      const colEl = $("#brief-collisions");
      const warns = brief.workload_warnings || [];
      if (warns.length) {
        colEl.innerHTML = renderCollisionsHtml(warns);
        colEl.classList.remove("hidden");
      } else {
        colEl.classList.add("hidden");
      }
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function renderPlanBoxHtml(taskId, plan) {
    const doneCount = (plan.steps || []).filter((s) => s.done).length;
    const totalCount = (plan.steps || []).length;
    const stepsHtml = (plan.steps || [])
      .map(
        (s, idx) => `
        <label class="plan-step-row ${s.done ? "done" : ""}">
          <input type="checkbox" data-toggle-step="${taskId}:${idx}" ${s.done ? "checked" : ""} />
          <span class="step-text" style="flex:1;">${esc(s.step)}</span>
          <span class="mono muted">${s.minutes}m</span>
        </label>`
      )
      .join("");

    const resHtml = (plan.resources || [])
      .map((r) => {
        const href = safeUrl(r.url);
        return href
          ? `<a class="source-link small" href="${esc(href)}" target="_blank" rel="noopener noreferrer">↗ ${esc(r.title)}</a>`
          : `<span class="small muted">${esc(r.title)}</span>`;
      })
      .join("");

    return `
      <div class="plan-box" data-plan-box="${taskId}">
        <div class="item-head">
          <div class="row gap-xs wrap">
            <span class="tag tag-plum">Action plan · ${doneCount}/${totalCount}</span>
            <span class="tag">~${plan.estimated_minutes} min</span>
            ${plan.model ? `<span class="mono muted">${esc(plan.model)}</span>` : ""}
          </div>
          <div class="row gap-xs">
            <button class="btn btn-subtle btn-xs" data-regen-plan="${taskId}">Regenerate</button>
            <button class="btn btn-ghost btn-xs" data-close-plan="${taskId}">Hide</button>
          </div>
        </div>
        ${plan.summary ? `<div class="small">${esc(plan.summary)}</div>` : ""}
        <div class="card-stack">${stepsHtml}</div>
        ${
          resHtml
            ? `<div class="plan-resources"><span class="mono muted">LIVE TAVILY RESOURCES</span>${resHtml}</div>`
            : ""
        }
      </div>
    `;
  }

  function wirePlanBoxEvents(taskId) {
    const box = document.querySelector(`[data-plan-box="${taskId}"]`);
    if (!box) return;
    box.querySelectorAll("[data-toggle-step]").forEach((cb) =>
      cb.addEventListener("change", async () => {
        const [tid, idx] = cb.dataset.toggleStep.split(":").map(Number);
        try {
          const updated = await api(`/api/tasks/${tid}/plan/steps/${idx}`, { method: "PATCH" });
          planCache.set(tid, updated);
          planProgress[String(tid)] = {
            done: updated.steps.filter((s) => s.done).length,
            total: updated.steps.length,
          };
          box.outerHTML = renderPlanBoxHtml(tid, updated);
          wirePlanBoxEvents(tid);
          updatePlanButtonLabel(tid);
        } catch (err) {
          toast(err.message, "error");
        }
      })
    );
    const regen = box.querySelector(`[data-regen-plan="${taskId}"]`);
    if (regen) regen.addEventListener("click", () => generatePlan(taskId));
    const closeBtn = box.querySelector(`[data-close-plan="${taskId}"]`);
    if (closeBtn) {
      closeBtn.addEventListener("click", () => {
        expandedPlans.delete(taskId);
        box.remove();
      });
    }
  }

  function updatePlanButtonLabel(taskId) {
    const btn = document.querySelector(`[data-plan-btn="${taskId}"]`);
    if (!btn) return;
    const prog = planProgress[String(taskId)];
    btn.textContent = prog ? `Plan (${prog.done}/${prog.total})` : "Build plan";
  }

  async function generatePlan(taskId) {
    const slot = document.querySelector(`[data-plan-slot="${taskId}"]`);
    if (slot) {
      slot.innerHTML = `<div class="shimmer-bar" style="margin:4px 8px 12px 28px;"><span class="pulse-dot"></span><span>Searching Tavily &amp; building action plan with Nemotron…</span></div>`;
    }
    try {
      const plan = await api(`/api/tasks/${taskId}/plan?include_research=true`, { method: "POST" });
      planCache.set(taskId, plan);
      planProgress[String(taskId)] = {
        done: plan.steps.filter((s) => s.done).length,
        total: plan.steps.length,
      };
      expandedPlans.add(taskId);
      if (slot) {
        slot.innerHTML = renderPlanBoxHtml(taskId, plan);
        wirePlanBoxEvents(taskId);
      }
      updatePlanButtonLabel(taskId);
      if (!$("#trace-drawer").classList.contains("hidden")) loadTraces();
      toast("Action plan ready.");
    } catch (err) {
      if (slot) slot.innerHTML = "";
      toast(err.message, "error");
    }
  }

  async function openOrBuildPlan(taskId) {
    const slot = document.querySelector(`[data-plan-slot="${taskId}"]`);
    if (!slot) return;
    if (expandedPlans.has(taskId) && slot.innerHTML.trim()) {
      expandedPlans.delete(taskId);
      slot.innerHTML = "";
      return;
    }
    if (planCache.has(taskId)) {
      expandedPlans.add(taskId);
      slot.innerHTML = renderPlanBoxHtml(taskId, planCache.get(taskId));
      wirePlanBoxEvents(taskId);
      return;
    }
    if (planProgress[String(taskId)]) {
      try {
        const saved = await api(`/api/tasks/${taskId}/plan`);
        planCache.set(taskId, saved);
        expandedPlans.add(taskId);
        slot.innerHTML = renderPlanBoxHtml(taskId, saved);
        wirePlanBoxEvents(taskId);
        return;
      } catch {
        // Fall through to build fresh plan
      }
    }
    await generatePlan(taskId);
  }

  async function loadTasks() {
    const st = $("#filter-status").value;
    const pr = $("#filter-priority").value;
    const q = new URLSearchParams();
    if (st === "active") q.set("include_completed", "false");
    else if (st !== "all") q.set("status", st);
    if (pr) q.set("priority", pr);

    try {
      const [tasks, progress] = await Promise.all([
        api(`/api/tasks?${q.toString()}`),
        api("/api/tasks/plans/progress"),
      ]);
      planProgress = progress || {};
      const list = $("#tasks-list");
      if (!tasks.length) {
        list.innerHTML = `<div class="empty-minimal">No tasks here yet. Capture a screenshot or press + New task.</div>`;
        return;
      }
      const tagMap = { extracted: "ext", suggested: "sug", user: "usr" };
      list.innerHTML = tasks
        .map((t) => {
          const due = t.due_date
            ? `${esc(t.due_date)}${t.due_date_source ? ` [${tagMap[t.due_date_source] || t.due_date_source}]` : ""}`
            : "no date";
          const prog = planProgress[String(t.id)];
          const planLabel = prog ? `Plan (${prog.done}/${prog.total})` : "Build plan";
          const existingPlanHtml =
            expandedPlans.has(t.id) && planCache.has(t.id)
              ? renderPlanBoxHtml(t.id, planCache.get(t.id))
              : "";
          return `
            <div class="task-block">
              <div class="dense-row">
                <div class="dense-main">
                  <div class="row gap-xs wrap">
                    <span class="mono muted">#${t.id}</span>
                    <span class="item-title">${esc(t.title)}</span>
                    <span class="tag tag-${esc(t.priority)}">${esc(t.priority)}</span>
                    <span class="tag">${esc(t.category)}</span>
                    ${t.status === "completed" ? `<span class="tag tag-ok">done</span>` : ""}
                  </div>
                  <div class="mono muted" style="margin-top:3px;">${due} · ${esc(t.source)}${t.confidence != null ? ` (${Math.round(t.confidence * 100)}%)` : ""}</div>
                </div>
                <div class="dense-actions">
                  <button class="btn btn-plum btn-xs" data-plan-btn="${t.id}">${planLabel}</button>
                  ${t.status !== "completed" ? `<button class="btn btn-subtle btn-xs" data-done="${t.id}">Complete</button>` : ""}
                  <button class="btn btn-danger-ghost btn-xs" data-del="${t.id}">Delete</button>
                </div>
              </div>
              <div data-plan-slot="${t.id}">${existingPlanHtml}</div>
            </div>
          `;
        })
        .join("");

      $$("[data-plan-btn]").forEach((b) =>
        b.addEventListener("click", () => openOrBuildPlan(Number(b.dataset.planBtn)))
      );
      expandedPlans.forEach((tid) => wirePlanBoxEvents(tid));

      $$("[data-done]").forEach((b) =>
        b.addEventListener("click", async () => {
          await api(`/api/tasks/${b.dataset.done}/complete`, { method: "POST" });
          await loadHealth();
          toast("Queued completion in Queue.");
        })
      );
      $$("[data-del]").forEach((b) =>
        b.addEventListener("click", async () => {
          await api(`/api/tasks/${b.dataset.del}`, { method: "DELETE" });
          await loadHealth();
          toast("Queued deletion in Queue.");
        })
      );
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------
  // View 4: Queue (with inline edit for create_task), Memory & Audit Log
  // ------------------------------------------------------------------
  async function loadApprovals() {
    try {
      const items = await api("/api/approvals");
      $("#btn-approve-all").disabled = items.length === 0;
      $("#btn-reject-all").disabled = items.length === 0;

      const list = $("#approvals-list");
      if (!items.length) {
        list.innerHTML = `<div class="empty-minimal">Queue is clear.</div>`;
        await loadHealth();
        return;
      }

      list.innerHTML = items
        .map((log) => {
          const d = log.action_data || {};
          const editable = log.action_type === "create_task";
          return `
            <div class="item-card">
              <div class="item-head">
                <div class="row gap-xs wrap" style="flex:1;">
                  <span class="tag tag-plum">${esc(log.action_type)}</span>
                  ${
                    editable
                      ? `<input class="inline-title" data-q-title="${log.id}" type="text" value="${esc(d.title || "")}" />`
                      : `<span class="item-title">${esc(log.result_summary)}</span>`
                  }
                </div>
                <div class="row gap-xs">
                  <button class="btn btn-plum btn-xs" data-ap="${log.id}">Approve</button>
                  <button class="btn btn-ghost btn-xs" data-rj="${log.id}">Reject</button>
                </div>
              </div>
              ${
                editable
                  ? `<div class="inline-edit-row">
                       <input class="field field-xs" data-q-date="${log.id}" type="date" value="${esc(d.due_date || "")}" />
                       <select class="field field-xs" data-q-priority="${log.id}">
                         <option value="high" ${d.priority === "high" ? "selected" : ""}>high</option>
                         <option value="medium" ${!d.priority || d.priority === "medium" ? "selected" : ""}>medium</option>
                         <option value="low" ${d.priority === "low" ? "selected" : ""}>low</option>
                       </select>
                       <select class="field field-xs" data-q-category="${log.id}">
                         <option value="study" ${d.category === "study" ? "selected" : ""}>study</option>
                         <option value="project" ${d.category === "project" ? "selected" : ""}>project</option>
                         <option value="work" ${d.category === "work" ? "selected" : ""}>work</option>
                         <option value="personal" ${d.category === "personal" ? "selected" : ""}>personal</option>
                         <option value="other" ${!d.category || d.category === "other" ? "selected" : ""}>other</option>
                       </select>
                     </div>`
                  : ""
              }
              <details class="raw-details">
                <summary class="mono">Payload #${log.id}</summary>
                <pre class="code-pre">${esc(JSON.stringify(d, null, 2))}</pre>
              </details>
            </div>
          `;
        })
        .join("");

      $$("[data-ap]").forEach((b) =>
        b.addEventListener("click", () => decideQueue(Number(b.dataset.ap), "approve"))
      );
      $$("[data-rj]").forEach((b) =>
        b.addEventListener("click", () => decideQueue(Number(b.dataset.rj), "reject"))
      );
      await loadHealth();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function decideQueue(id, action) {
    try {
      const fetchOpts = { method: "POST" };
      if (action === "approve") {
        const titleEl = document.querySelector(`[data-q-title="${id}"]`);
        if (titleEl) {
          const dateEl = document.querySelector(`[data-q-date="${id}"]`);
          const priEl = document.querySelector(`[data-q-priority="${id}"]`);
          const catEl = document.querySelector(`[data-q-category="${id}"]`);
          fetchOpts.headers = { "Content-Type": "application/json" };
          fetchOpts.body = JSON.stringify({
            title: titleEl.value.trim() || undefined,
            due_date: dateEl && dateEl.value ? dateEl.value : null,
            clear_due_date: Boolean(dateEl && !dateEl.value),
            priority: priEl ? priEl.value : undefined,
            category: catEl ? catEl.value : undefined,
          });
        }
      }
      const res = await api(`/api/approvals/${id}/${action}`, fetchOpts);
      toast(res.message);
      await loadApprovals();
      await loadMemoryAndLogs();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function loadMemoryAndLogs() {
    try {
      const [mems, logs] = await Promise.all([
        api("/api/memories?limit=30"),
        api("/api/logs?limit=30"),
      ]);
      $("#logs-count").textContent = `${logs.length} recent`;

      $("#memory-list").innerHTML = mems.length
        ? mems
            .map(
              (m) => `
              <div class="dense-row">
                <div class="dense-main">
                  <div class="row gap-xs"><span class="tag tag-plum">${esc(m.category)}</span><span class="mono muted">imp ${m.importance}</span></div>
                  <div style="margin-top:3px;">${esc(m.content)}</div>
                </div>
                <button class="btn btn-danger-ghost btn-xs" data-del-mem="${m.id}">Remove</button>
              </div>`
            )
            .join("")
        : `<div class="empty-minimal">No saved context yet.</div>`;

      $$("[data-del-mem]").forEach((b) =>
        b.addEventListener("click", async () => {
          await api(`/api/memories/${b.dataset.delMem}`, { method: "DELETE" });
          loadMemoryAndLogs();
        })
      );

      $("#logs-list").innerHTML = logs.length
        ? logs
            .map(
              (l) => `
              <div class="dense-row">
                <div class="dense-main">
                  <div class="row gap-xs wrap">
                    <span class="mono muted">#${l.id}</span>
                    <span class="mono">${esc(l.action_type)}</span>
                    <span class="tag ${l.approval_status === "approved" ? "tag-ok" : l.approval_status === "rejected" ? "tag-warn" : "tag-plum"}">${esc(l.approval_status)}</span>
                    <span class="tag">${esc(l.execution_status)}</span>
                  </div>
                  <div class="small muted">${esc(l.result_summary)}</div>
                </div>
              </div>`
            )
            .join("")
        : `<div class="empty-minimal">No actions logged yet.</div>`;
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------
  // View 5: Research
  // ------------------------------------------------------------------
  function renderResearch(r) {
    const out = $("#research-output");
    out.classList.remove("hidden");
    const sources = (r.sources || [])
      .map((s, i) => {
        const href = safeUrl(s.url);
        const title = href
          ? `<a class="source-link" href="${esc(href)}" target="_blank" rel="noopener noreferrer">${i + 1}. ${esc(s.title)}</a>`
          : `${i + 1}. ${esc(s.title)}`;
        return `
          <div class="item-card">
            <div>${title}</div>
            <div class="mono muted truncate">${esc(s.url)}</div>
            ${s.snippet ? `<div class="small muted">${esc(s.snippet)}</div>` : ""}
          </div>
        `;
      })
      .join("");

    const listSec = (heading, arr) =>
      arr?.length
        ? `<div class="panel"><div class="label" style="margin-bottom:8px;">${heading}</div><ul style="margin:0 0 0 18px;padding:0;display:flex;flex-direction:column;gap:5px;">${arr
            .map((x) => `<li>${esc(x)}</li>`)
            .join("")}</ul></div>`
        : "";

    out.innerHTML = `
      <div class="card-stack">
        <div class="panel">
          <div class="panel-head">
            <span class="label">Summary</span>
            <span class="mono muted">${r.synthesized_by_model && r.model ? `Tavily + ${esc(r.model)}` : "Tavily live"}</span>
          </div>
          <div>${esc(r.executive_summary)}</div>
        </div>
        ${listSec("Key findings", r.key_findings)}
        ${listSec("Suggested next steps", r.suggested_next_steps)}
        <div class="panel">
          <div class="label" style="margin-bottom:10px;">Sources (${(r.sources || []).length})</div>
          <div class="card-stack">${sources || '<div class="empty-minimal">No sources returned.</div>'}</div>
        </div>
      </div>
    `;
  }

  // ------------------------------------------------------------------
  // Home Direct Chat
  // ------------------------------------------------------------------
  function appendBubble(role, text, meta = "") {
    const feed = $("#chat-messages");
    const div = document.createElement("div");
    div.className = `bubble ${role}`;
    div.innerHTML = role === "assistant" ? safeMarkdown(text) : esc(text);
    if (meta) {
      const m = document.createElement("div");
      m.className = "bubble-meta";
      m.textContent = meta;
      div.appendChild(m);
    }
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
  }

  async function loadConversations() {
    try {
      const msgs = await api("/api/conversations?limit=30");
      $("#chat-messages").innerHTML = "";
      chatHistory = [];
      if (!msgs.length) {
        $("#home-prompts").classList.remove("hidden");
        appendBubble("assistant", "Hey Arya — ask me about your day, search anything live, or open Capture to turn screenshots and PDFs into tasks.");
        return;
      }
      $("#home-prompts").classList.add("hidden");
      msgs.forEach((m) => {
        appendBubble(m.role, m.content);
        if (m.role === "user" || m.role === "assistant") {
          chatHistory.push({ role: m.role, content: m.content });
        }
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------
  // Live Runtime Trace Drawer
  // ------------------------------------------------------------------
  async function loadTraces() {
    try {
      const traces = await api("/api/traces?limit=25");
      const list = $("#trace-list");
      if (!traces.length) {
        list.innerHTML = `<div class="empty-minimal">No runtime calls yet in this session. Analyze a screenshot, build a plan, search, or chat to inspect live provenance.</div>`;
        return;
      }
      list.innerHTML = traces
        .map((tr) => {
          const tags = (tr.provider_tags || [])
            .map((t) => `<span class="tag tag-plum">${esc(t)}</span>`)
            .join("");
          const steps = (tr.steps || [])
            .map(
              (s) => `
              <div class="trace-step">
                <span><strong>${esc(s.stage)}</strong> <span class="muted">${esc(s.detail)}</span></span>
                ${s.duration_ms != null ? `<span class="mono muted">${(s.duration_ms / 1000).toFixed(2)}s</span>` : ""}
              </div>`
            )
            .join("");
          const meta = [
            tr.total_ms ? `${(tr.total_ms / 1000).toFixed(2)}s` : null,
            tr.tokens ? `${tr.tokens} tok` : null,
          ]
            .filter(Boolean)
            .join(" · ");
          return `
            <div class="trace-card">
              <div class="item-head">
                <span class="mono">${esc(tr.workflow)}</span>
                <span class="mono muted">${esc(meta)}</span>
              </div>
              <div class="small">${esc(tr.summary)}</div>
              <div class="row gap-xs wrap">${tags}</div>
              <div class="card-stack" style="gap:4px;">${steps}</div>
            </div>
          `;
        })
        .join("");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function toggleTraceDrawer(forceOpen) {
    const drawer = $("#trace-drawer");
    const shouldOpen = forceOpen !== undefined ? forceOpen : drawer.classList.contains("hidden");
    drawer.classList.toggle("hidden", !shouldOpen);
    if (shouldOpen) loadTraces();
  }

  // ------------------------------------------------------------------
  // Command Palette (Ctrl+K)
  // ------------------------------------------------------------------
  const COMMANDS = [
    { label: "Home — Greeting & Direct Chat", key: "1", run: () => { switchView("home"); setTimeout(() => $("#chat-input").focus(), 40); } },
    { label: "Capture — Screenshots & PDFs to Action", key: "2", run: () => switchView("capture") },
    { label: "Run sample screenshot with Nemotron VL", key: "D", run: () => { switchView("capture"); $("#btn-demo-sample").click(); } },
    { label: "Tasks, Action Plans & Daily Briefing", key: "3", run: () => switchView("tasks") },
    { label: "Export dated tasks to Calendar (.ics)", key: "E", run: () => { window.location.href = "/api/tasks/export.ics"; } },
    { label: "Approval Queue, Memory & Audit Logs", key: "4", run: () => switchView("queue") },
    { label: "Live Research (Tavily)", key: "5", run: () => { switchView("research"); setTimeout(() => $("#search-query").focus(), 40); } },
    { label: "Toggle Live Runtime Trace Drawer", key: "T", run: () => toggleTraceDrawer() },
  ];

  function openCmd() {
    $("#cmd-backdrop").classList.remove("hidden");
    $("#cmd-input").value = "";
    cmdIndex = 0;
    renderCmdList("");
    setTimeout(() => $("#cmd-input").focus(), 20);
  }

  function closeCmd() {
    $("#cmd-backdrop").classList.add("hidden");
  }

  function renderCmdList(query) {
    const q = query.trim().toLowerCase();
    const filtered = COMMANDS.filter((c) => !q || c.label.toLowerCase().includes(q));
    cmdIndex = Math.min(cmdIndex, Math.max(0, filtered.length - 1));
    $("#cmd-list").innerHTML = filtered
      .map(
        (c, i) => `
        <button class="cmd-item ${i === cmdIndex ? "selected" : ""}" data-cmd-idx="${i}">
          <span>${esc(c.label)}</span>
          <kbd>${esc(c.key)}</kbd>
        </button>`
      )
      .join("");
    $$("[data-cmd-idx]").forEach((btn, i) => {
      btn.addEventListener("click", () => {
        closeCmd();
        filtered[i].run();
      });
    });
    return filtered;
  }

  // ------------------------------------------------------------------
  // Events & Shortcuts
  // ------------------------------------------------------------------
  function bindEvents() {
    $("#btn-home").addEventListener("click", () => switchView("home"));
    $("#btn-home-capture").addEventListener("click", () => switchView("capture"));
    $$(".chip").forEach((c) =>
      c.addEventListener("click", () => {
        $("#chat-input").value = c.dataset.prompt || "";
        $("#form-chat").requestSubmit();
      })
    );
    $$(".seg-btn").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));

    // Trace drawer
    $("#btn-trace").addEventListener("click", () => toggleTraceDrawer());
    $("#btn-trace-close").addEventListener("click", () => toggleTraceDrawer(false));
    $("#btn-trace-refresh").addEventListener("click", loadTraces);

    // Runtime popover
    $("#btn-status").addEventListener("click", (e) => {
      e.stopPropagation();
      $("#status-popover").classList.toggle("hidden");
    });
    document.addEventListener("click", (e) => {
      if (!$("#status-popover").contains(e.target) && e.target !== $("#btn-status")) {
        $("#status-popover").classList.add("hidden");
      }
    });
    $("#pop-open-memory").addEventListener("click", () => switchView("queue"));
    $("#pop-refresh").addEventListener("click", () => {
      loadHealth();
      toast("Refreshed.");
    });

    // Command palette
    $("#btn-cmd").addEventListener("click", openCmd);
    $("#cmd-backdrop").addEventListener("click", (e) => {
      if (e.target === $("#cmd-backdrop")) closeCmd();
    });
    $("#cmd-input").addEventListener("input", (e) => renderCmdList(e.target.value));
    $("#cmd-input").addEventListener("keydown", (e) => {
      const list = renderCmdList($("#cmd-input").value);
      if (e.key === "ArrowDown") {
        e.preventDefault();
        cmdIndex = (cmdIndex + 1) % Math.max(1, list.length);
        renderCmdList($("#cmd-input").value);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        cmdIndex = (cmdIndex - 1 + Math.max(1, list.length)) % Math.max(1, list.length);
        renderCmdList($("#cmd-input").value);
      } else if (e.key === "Enter" && list[cmdIndex]) {
        e.preventDefault();
        closeCmd();
        list[cmdIndex].run();
      }
    });

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        $("#cmd-backdrop").classList.contains("hidden") ? openCmd() : closeCmd();
      } else if (e.key === "Escape") {
        closeCmd();
        toggleTraceDrawer(false);
        $("#status-popover").classList.add("hidden");
      }
    });

    // Clipboard paste anywhere on Capture view (supports chaining multiple pastes!)
    document.addEventListener("paste", (e) => {
      if (activeView !== "capture") return;
      const items = e.clipboardData?.items || [];
      const extMap = { "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp" };
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            const ext = extMap[blob.type] || "png";
            const file = new File([blob], `clipboard_${selectedFiles.length + 1}.${ext}`, {
              type: blob.type || "image/png",
            });
            addSelectedFiles([file]);
            toast("Screenshot pasted from clipboard.");
          }
          break;
        }
      }
    });

    // Multi-file Dropzone
    const dz = $("#dropzone");
    const fi = $("#file-input");
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") fi.click();
    });
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files?.length) addSelectedFiles(e.dataTransfer.files);
    });
    fi.addEventListener("change", () => {
      if (fi.files?.length) addSelectedFiles(fi.files);
      fi.value = "";
    });
    $("#btn-clear-file").addEventListener("click", () => {
      selectedFiles = [];
      renderPreviewStrip();
    });
    $("#btn-analyze").addEventListener("click", () => {
      if (!selectedFiles.length) return;
      if (selectedFiles.length === 1) {
        const fd = new FormData();
        fd.append("file", selectedFiles[0]);
        runImageAnalysis(
          "/api/analyze-image?queue_approvals=true",
          { method: "POST", body: fd },
          `Reading ${selectedFiles[0].name} with Nemotron 3.5 Super VL…`
        );
      } else {
        const fd = new FormData();
        selectedFiles.forEach((f) => fd.append("files", f));
        runImageAnalysis(
          "/api/analyze-batch?queue_approvals=true",
          { method: "POST", body: fd },
          `Reading ${selectedFiles.length} files & checking deadline collisions…`
        );
      }
    });
    $("#btn-demo-sample").addEventListener("click", () => {
      runImageAnalysis(
        "/api/analyze-sample?queue_approvals=true",
        { method: "POST" },
        "Analyzing demo screenshot with Nemotron 3.5 Super VL…"
      );
    });
    $("#btn-approve-extracted").addEventListener("click", async () => {
      const ids = [...lastQueuedIds];
      for (const id of ids) await handleInlineDecision(id, "approve");
    });

    // Briefing & Tasks
    $("#btn-reload-brief").addEventListener("click", loadToday);
    $("#brief-ai-toggle").addEventListener("change", loadToday);
    $("#filter-status").addEventListener("change", loadTasks);
    $("#filter-priority").addEventListener("change", loadTasks);
    $("#btn-toggle-add-task").addEventListener("click", () => $("#form-add-task").classList.toggle("hidden"));
    $("#form-add-task").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await api("/api/tasks", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: $("#new-task-title").value.trim(),
            due_date: $("#new-task-due").value || null,
            priority: $("#new-task-priority").value,
            category: $("#new-task-category").value,
            auto_approve: true,
          }),
        });
        $("#new-task-title").value = "";
        $("#new-task-due").value = "";
        $("#form-add-task").classList.add("hidden");
        await Promise.all([loadHealth(), loadTasks(), loadToday()]);
        toast(res.message || "Task saved.");
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // Bulk approvals
    $("#btn-approve-all").addEventListener("click", async () => {
      const items = await api("/api/approvals");
      for (const item of items) await decideQueue(item.id, "approve");
    });
    $("#btn-reject-all").addEventListener("click", async () => {
      const items = await api("/api/approvals");
      for (const item of items) await api(`/api/approvals/${item.id}/reject`, { method: "POST" });
      toast(`Rejected ${items.length} item(s).`);
      loadApprovals();
      loadMemoryAndLogs();
    });

    // Memory
    $("#form-memory").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await api("/api/memories", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            content: $("#mem-content").value.trim(),
            category: $("#mem-category").value,
            importance: Number($("#mem-importance").value),
          }),
        });
        $("#mem-content").value = "";
        toast(res.created ? "Saved to memory." : "Already saved.");
        loadMemoryAndLogs();
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // Research
    $("#form-search").addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = $("#search-query").value.trim();
      if (!query) return;
      $("#research-loading").classList.remove("hidden");
      $("#btn-search").disabled = true;
      try {
        const report = await api("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query,
            max_results: Number($("#search-count").value),
            synthesize: $("#search-synth").checked,
          }),
        });
        renderResearch(report);
        if (!$("#trace-drawer").classList.contains("hidden")) loadTraces();
      } catch (err) {
        toast(err.message, "error");
      } finally {
        $("#research-loading").classList.add("hidden");
        $("#btn-search").disabled = false;
      }
    });

    // Chat
    $("#form-chat").addEventListener("submit", async (e) => {
      e.preventDefault();
      const input = $("#chat-input");
      const msg = input.value.trim();
      if (!msg) return;
      input.value = "";
      $("#home-prompts").classList.add("hidden");
      appendBubble("user", msg);
      $("#btn-send-chat").disabled = true;
      try {
        const res = await api("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: msg, history: chatHistory.slice(-10) }),
        });
        const meta = [
          res.model,
          res.latency_ms ? `${(res.latency_ms / 1000).toFixed(1)}s` : null,
          res.tools_used?.length ? `tools: ${res.tools_used.join(", ")}` : null,
        ]
          .filter(Boolean)
          .join(" · ");
        appendBubble("assistant", res.content, meta);
        chatHistory.push({ role: "user", content: msg });
        chatHistory.push({ role: "assistant", content: res.content });
        if (res.queued_approvals?.length) {
          toast(`Queued ${res.queued_approvals.length} action(s) in Queue.`);
        }
        await loadHealth();
        if (!$("#trace-drawer").classList.contains("hidden")) loadTraces();
      } catch (err) {
        appendBubble("assistant", `Error: ${err.message}`);
      } finally {
        $("#btn-send-chat").disabled = false;
        input.focus();
      }
    });
    $("#btn-clear-chat").addEventListener("click", async () => {
      await api("/api/conversations", { method: "DELETE" });
      chatHistory = [];
      loadConversations();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    updateGreeting();
    loadHealth();
    loadConversations();
  });
})();
