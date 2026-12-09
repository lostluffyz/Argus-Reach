const HI = {
  "Water": "Water / पानी",
  "Food": "Food / भोजन",
  "Meal": "Meal / भोजन",
  "Toilet": "Toilet / शौचालय",
  "Washroom": "Washroom / शौचालय",
  "Medicine": "Medicine / दवा",
  "Medicine request": "Medicine / दवा",
  "Help": "Help / मदद",
  "Assistance": "Assistance / सहायता",
  "Repositioning": "Repositioning / करवट बदलना",
  "Emergency help": "Emergency Help / आपातकालीन मदद",
  "Pain": "Pain / दर्द",
  "Yes": "Yes / हाँ",
  "No": "No / नहीं",
  "Family": "Family / परिवार"
};
let alertMode = "OFF";
try { alertMode = localStorage.getItem("argus_alert_mode") || "OFF"; } catch {}
let activeSessionId;
let seenRequests = new Set();
let seenSafety = new Set();
let seenBaseline = false;
let careLanguage = "en";
let lastEstopState = false;
let audioContext;
const DIR_ARROWS = {
  "FORWARD": "▲",
  "BACKWARD": "▼",
  "LEFT": "◀",
  "RIGHT": "▶",
  "STOP": "■"
};

const alertSel = document.getElementById("alertPrefSel");
if (alertSel) alertSel.value = alertMode;
function saveAlertPref() {
  alertMode = document.getElementById("alertPrefSel").value;
  try { localStorage.setItem("argus_alert_mode", alertMode); } catch {}
}
function playChime(isEmergency) {
  if (alertMode === "OFF") return;
  if (alertMode === "EMERGENCY_ONLY" && !isEmergency) return;
  try {
    const ctx = audioContext;
    if (ctx?.state !== "running") return;
    const osc = ctx.createOscillator();
    osc.type = "sine"; osc.frequency.value = isEmergency ? 1040 : 880;
    osc.connect(ctx.destination); osc.start();
    osc.stop(ctx.currentTime + (isEmergency ? 0.28 : 0.18));
  } catch (e) {}
}

const byId = id => document.getElementById(id);
const text = (id, value) => {
  const node = byId(id);
  if (node.textContent !== String(value)) node.textContent = value;
};
const badge = (id, value, tone) => {
  text(id, value);
  byId(id).className = "badge " + tone;
};
const escapeHtml = value => String(value ?? "").replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const requestName = name => {
  const [en, hi] = (HI[name] || name || "").split(" / ");
  if (careLanguage === "hi" && hi) return `<span lang="hi">${escapeHtml(hi)}</span> ${escapeHtml(en)}`;
  return escapeHtml(en) + (hi ? ` <span lang="hi">${escapeHtml(hi)}</span>` : "");
};
const pct = value => Math.round((value || 0) * 100) + "%";
const markupCache = new WeakMap();

function updateMarkup(id, markup) {
  const container = byId(id);
  if (markupCache.get(container) === markup) return;
  const action = document.activeElement;
  const hadActionFocus = container.contains(action) && action.matches("button[data-action]");
  container.innerHTML = markup;
  markupCache.set(container, markup);
  if (hadActionFocus) {
    const buttons = [...container.querySelectorAll("button[data-action]")];
    const next = buttons.find(button => button.dataset.id === action.dataset.id &&
      button.dataset.action === action.dataset.action) ||
      buttons.find(button => button.dataset.id === action.dataset.id) ||
      buttons[0] || byId(id === "reqList" ? "historyHeading" : "requestsHeading");
    next.focus({preventScroll: true});
  }
}

const actionFeedback = byId("actionFeedback");
function showFeedback(message, failed = false) {
  actionFeedback.toggleAttribute("data-error", failed);
  actionFeedback.textContent = message;
}

async function post(button, endpoint, payload, successMessage, onSuccess) {
  if (button.disabled || !activeSessionId) return;
  button.disabled = true;
  showFeedback("Sending…");
  try {
    const response = await fetch(endpoint, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({...payload, session_id: activeSessionId}), signal: AbortSignal.timeout(5000),
    });
    if (response.status === 401) {
      location.replace("/login");
      return;
    }
    const data = await response.json();
    if (!response.ok || data.accepted === false || data.ok === false) {
      const notice = response.status === 409 ? "This item has already changed. Check its status and try again."
        : data.accepted === false ? "The request was declined. It may already be pending."
        : "Care could not complete this action. Check the details and retry.";
      showFeedback(notice, true);
      return;
    }
    if (onSuccess) onSuccess(data);
    showFeedback(successMessage);
  } catch {
    showFeedback("Care did not confirm this action. Check its status before retrying.", true);
  } finally {
    button.disabled = false;
    refresh();
  }
}

function addButton(row, name, handler, urgent = false) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = name;
  if (urgent) button.className = "emerg";
  button.addEventListener("click", () => handler(button));
  byId(row).appendChild(button);
}

for (const type of ["Help", "Pain", "Water", "Food", "Toilet", "Medicine", "Yes", "No", "Family"]) {
  addButton("simButtons", HI[type], button => post(button, "/api/simulate", {request_type: type},
    "Simulated request created."), type === "Help" || type === "Pain");
}
for (const [type, label] of [
  ["POSSIBLE_FALL", "Possible fall"], ["POSSIBLE_SEIZURE", "Possible seizure"],
  ["NO_RESPONSE", "No response"], ["CAMERA_BLOCKED", "Camera blocked"],
]) {
  addButton("simSafetyButtons", label + " (SIM)", button => post(button, "/api/safety/simulate",
    {event_type: type, confidence: .88}, "Simulated safety cue created."), true);
}

byId("resumeRestEyesBtn").addEventListener("click", event => {
  post(event.currentTarget, "/api/patient/resume_rest", {source: "argus_care_mobile"},
    "Resume requested from Care.");
});

function sendReply(button, message, onSuccess) {
  return post(button, "/api/patient/reply", {message, sent_by: "argus_care_mobile"}, "Reply sent.", onSuccess);
}
for (const preset of ["Someone is coming", "Please wait", "Request received", "Request completed"]) {
  addButton("quickReplyRow", preset, button => sendReply(button, preset));
}
function bindForm(id, handler) {
  const form = byId(id);
  form.addEventListener("submit", event => {
    event.preventDefault();
    handler(form.querySelector("button[type=submit]"));
  });
}
bindForm("replyForm", button => {
  const input = byId("customReplyInput");
  const message = input.value.trim();
  if (!message) {
    showFeedback("Enter a reply before sending.", true);
    input.focus();
    return;
  }
  sendReply(button, message, () => {
    if (input.value.trim() === message) input.value = "";
  });
});
bindForm("reminderForm", button => {
  const input = byId("remTitleInput");
  const title = input.value.trim();
  if (!title) {
    showFeedback("Enter a reminder label.", true);
    input.focus();
    return;
  }
  post(button, "/api/reminders", {title, language: careLanguage, interval_min: Number(byId("remIntervalInput").value)}, "Reminder added.",
    () => { if (input.value.trim() === title) input.value = ""; });
});
alertSel.addEventListener("change", saveAlertPref);

const cardActions = {
  ackReq: ["requests", "ack", {acknowledged_by: "argus_care_mobile"}, "Request acknowledged."],
  resolveReq: ["requests", "resolve", {resolved_by: "argus_care_mobile", note: "Completed"}, "Request resolved."],
  ackSafety: ["safety", "ack", {acknowledged_by: "argus_care_mobile"}, "Safety alert acknowledged."],
  resolveSafety: ["safety", "resolve", {resolved_by: "argus_care_mobile", note: "Verified in person"}, "Safety alert resolved."],
};
document.addEventListener("click", event => {
  const button = event.target.closest("button[data-action][data-id]");
  if (!button || !Object.hasOwn(cardActions, button.dataset.action)) return;
  const [resource, verb, payload, status] = cardActions[button.dataset.action];
  post(button, `/api/${resource}/${encodeURIComponent(button.dataset.id)}/${verb}`, payload, status);
});

const statusTag = (status, tone) => `<span class="badge ${tone}">${escapeHtml(status)}</span>`;
const actionButton = (css, action, id, label) =>
  `<button type="button" class="${css}" data-action="${action}" data-id="${escapeHtml(id)}">${label}</button>`;
const requestStatus = request => statusTag(request.status, request.status === "PENDING" ? "warn" : "ok");
const requestPriority = request => statusTag(request.priority || "NORMAL", request.priority === "HIGH" ? "bad" : "badge-neutral");
const requestTitle = request => `<strong class="request-name">${requestName(request.request_type)}</strong>`;
const requestMeta = request => `${escapeHtml(request.timestamp_utc)} · ${escapeHtml(request.source)} · ${escapeHtml(request.delivery_state || "DELIVERED")}`;

let latestRequests = [];
let loaded = false;
let reconnectFailures = 0;
let refreshTimer;
let inFlight = false;
let refreshQueued = false;

function renderHistory() {
  const query = byId("reqFilterQ").value.trim().toLowerCase();
  const date = byId("reqFilterDate").value;
  const status = byId("reqFilterStatus").value;
  const matches = latestRequests.filter(r => (!date || r.timestamp_utc.startsWith(date)) &&
    (!status || r.status === status) &&
    (!query || [r.request_type, r.request_id, r.label_hi].some(value => String(value || "").toLowerCase().includes(query))));
  updateMarkup("reqList", matches.map(r => `
    <article class="req-card">
      <div>${requestTitle(r)} ${requestStatus(r)} ${requestPriority(r)}</div>
      <div class="notice">${requestMeta(r)} · ID: ${escapeHtml(r.request_id)}</div>
      <div class="notice">Ack: ${escapeHtml(r.acknowledgement_state || r.status)}
        · Resolution: ${escapeHtml(r.resolution_state || "OPEN")}
        ${r.acknowledged_by ? " · By " + escapeHtml(r.acknowledged_by) : ""}
        ${r.response_time_s == null ? "" : " · Response " + escapeHtml(r.response_time_s) + "s"}
        ${r.caregiver_reply ? " · Reply: " + escapeHtml(r.caregiver_reply) : ""}</div>
      ${r.status === "RESOLVED" ? "" : `<div class="btn-row">${actionButton("resolve", "resolveReq", r.request_id, "Resolve")}</div>`}
    </article>`).join("") || `<p class="empty">${latestRequests.length ? "No requests match these filters." : "No request history yet."}</p>`);
}
byId("reqFilterQ").addEventListener("input", () => { if (loaded) renderHistory(); });
for (const id of ["reqFilterDate", "reqFilterStatus"]) {
  byId(id).addEventListener("change", () => { if (loaded) renderHistory(); });
}

function renderRequestCards(requests, escalated) {
  return requests.map(r => `
    <article class="req-card">
      <div>${requestTitle(r)} ${requestStatus(r)} ${requestPriority(r)}</div>
      <div class="notice">${requestMeta(r)}</div>
      ${escalated.includes(r.request_id) ? '<p class="notice">SIMULATED · Unanswered for 30 seconds</p>' : ""}
      <div class="btn-row">
        ${r.status === "PENDING" ? actionButton("ack", "ackReq", r.request_id, "Acknowledge") : ""}
        ${r.status !== "RESOLVED" ? actionButton("resolve", "resolveReq", r.request_id, "Resolve") : ""}
      </div>
    </article>`).join("");
}

function renderRequests(s) {
  latestRequests = s.requests || [];
  const pending = latestRequests.filter(r => r.status === "PENDING");
  const fresh = pending.filter(r => !seenRequests.has(r.request_id));
  latestRequests.forEach(r => seenRequests.add(r.request_id));
  if (seenBaseline && fresh.length) playChime(fresh.some(r => r.priority === "HIGH"));
  const escalated = s.simulated_escalation_request_ids || [];
  const urgent = (s.urgent_requests || []).filter(r => r.status !== "RESOLVED");
  const urgentIds = new Set(urgent.map(r => r.request_id));
  const recent = (s.recent_requests || latestRequests.slice(0, 4)).filter(r => !urgentIds.has(r.request_id));
  text("pendingCount", pending.length + (careLanguage === "hi" ? " लंबित" : " pending"));
  byId("urgentRequestsSection").hidden = !urgent.length;
  updateMarkup("urgentRequestsList", renderRequestCards(urgent, escalated));
  byId("pendingList").removeAttribute("aria-busy");
  updateMarkup("pendingList", renderRequestCards(recent, escalated) || '<p class="empty">No recent requests here.</p>');

  const latest = s.latest_request;
  const reply = s.latest_caregiver_reply;
  updateMarkup("latestReqCard", latest ? `
    <div class="request-meta">${requestTitle(latest)} ${requestStatus(latest)} ${requestPriority(latest)}
      <div class="notice">${requestMeta(latest)}</div>
    </div>${reply ? `<p class="notice success-text">Last reply: ${escapeHtml(reply.message)} · ${escapeHtml(reply.timestamp_utc)}</p>` : ""}`
    : '<p class="muted">No request received yet.</p>');
  const an = s.analytics || {};
  text("analyticsLine", `Total ${an.total_requests || 0} · High priority ${an.high_priority_count || 0} · Mean response ${an.mean_response_time_s == null ? "unavailable" : an.mean_response_time_s + "s"}`);
  renderHistory();
}

function renderSafety(s, telemetry) {
  const sup = s.safety_supervisor || {};
  const state = sup.state || "UNKNOWN";
  const tone = {NORMAL: "ok", ALERT_ACTIVE: "bad"}[state] || "warn";
  const events = (sup.events || []).filter(event => event.state !== "RESOLVED");
  const stop = Boolean(telemetry.emergency_stop);
  const eventCount = events.length ? ` · ${events.length} ACTIVE` : "";
  badge("supBadge", (stop ? "E-STOP ACTIVE" : "SAFETY: " + state.replaceAll("_", " ")) + eventCount,
    stop ? "bad" : tone);
  text("supStateVal", state);
  text("mobLockVal", sup.mobility_locked ? "LOCKED (UNSAFE)" : "UNLOCKED (DISARMED)");
  const newWatch = events.some(event => !seenSafety.has(event.event_id) &&
    event.severity === "URGENT" && !["HELP_REQUEST", "PAIN_REQUEST"].includes(event.event_type));
  events.forEach(event => seenSafety.add(event.event_id));
  if (seenBaseline && ((stop && !lastEstopState) || newWatch)) playChime(true);
  lastEstopState = stop;
  byId("urgentSafetySection").hidden = !events.length && !stop;
  text("mobLockBanner", stop ? "E-STOP ACTIVE. Reset is local. Physical motor: STOP."
    : sup.mobility_locked ? "Mobility locked. Resolve after verifying in person. The simulator stays disarmed."
    : "Verify the active alert in person.");
  updateMarkup("urgentSafetyList", events.map(event => `
    <article class="req-card">
      <strong>${escapeHtml(event.event_type.replaceAll("_", " "))}</strong>
      ${statusTag(event.state, event.state === "ALERT_ACTIVE" ? "bad" : "warn")}
      ${event.simulated ? statusTag("SIMULATED", "warn") : ""}
      <p class="notice">${escapeHtml(event.severity)} · ${escapeHtml(event.duration_s)}s
        · Escalation ${event.escalation_triggered ? "triggered: " + escapeHtml(event.escalation_target) : "monitoring (" + escapeHtml(sup.escalation_timeout_s || 30) + "s)"}</p>
      <p class="notice">${escapeHtml(event.created_utc)} · ${escapeHtml(event.source)} · ${escapeHtml(event.note)}</p>
      ${event.event_type === "POSSIBLE_SEIZURE" ? `
      <div class="notice">
        <strong>Seizure first-aid steps (clinician review required):</strong>
        <ol>
          <li>Put the brakes on. Keep the patient in the chair with the belt fastened, or support them.</li>
          <li>Cushion the head. Do not hold them down.</li>
          <li>Put nothing in the mouth.</li>
          <li>Time it (${escapeHtml(event.duration_s)}s). Call 112 if it lasts over 5 minutes, repeats, is the first seizure, causes injury, or breathing is difficult.</li>
        </ol>
      </div>` : ""}
      <div class="btn-row">
        ${event.state === "ALERT_ACTIVE" ? actionButton("ack", "ackSafety", event.event_id, "Acknowledge alert") : ""}
        ${actionButton("resolve", "resolveSafety", event.event_id, "Resolve alert")}
      </div>
    </article>`).join(""));
}

function renderSystem(s, t, connected) {
  const counts = s.counts || {};
  const sim = t.simulated_direction || "STOP";
  const proposed = t.proposed_command || "STOP";
  const camera = s.camera_health || {};
  const comp = s.companion_status || {};
  const mode = s.communication_mode || {};
  const watch = s.watch_status || {};
  const reminders = s.reminders || [];
  const status = {
    modeVal: t.app_mode || "UNKNOWN",
    trackVal: t.tracking_available || t.hand_tracking_available ? "AVAILABLE · " + pct(t.tracking_quality) : "UNAVAILABLE",
    modelVal: `Hand ${t.hand_model_ok ? "OK" : "unavailable"} · Gaze ${t.gaze_model_ok ? "OK" : "unavailable"} · ${t.gaze_backend || "—"} · ${t.calibration_quality || "—"}`,
    handVal: `${t.hand_gesture || "—"} · ${pct(t.hand_confidence)}`,
    gazeVal: `${t.eye_state || "—"} / ${t.gaze_direction || "—"}`, simVal: `${t.safety_state || "—"} / ${sim}`,
    accSimVal: sim, propCmdVal: proposed, dirLabel: (sim !== "STOP" ? "SIM: " + sim : "PROPOSED: " + proposed),
    dirArrow: DIR_ARROWS[sim !== "STOP" ? sim : proposed] || "■",
    predGestVal: t.hand_gesture || "NO HAND", stableGestVal: t.stable_gesture || "UNKNOWN",
    confVal: pct(t.hand_confidence), armedVal: t.armed ? "YES" : "NO", estopVal: t.emergency_stop ? "ACTIVE" : "CLEAR",
    motorVal: t.actual_motor_command + " (DISABLED)", physMotVal: t.actual_motor_command + " (DISABLED)",
    handModelVal: t.active_hand_model || "—", rejVal: t.safety_rejection_reason || "—", telemTsVal: t.timestamp_utc || "—",
    perfVal: `${Number(t.fps || 0).toFixed(1)} FPS · ${counts.pending || 0} P / ${counts.acknowledged || 0} A / ${counts.resolved || 0} R`,
    camHealthVal: camera.status && camera.status !== "UNKNOWN" ? camera.status : (t.tracking_available ? "OK" : "UNAVAILABLE"),
    companionVal: `${comp.expression || "IDLE"} · ${comp.hardware_enabled ? "HW" : "VIRTUAL"}`,
    watchSummaryLine: `Source: ${watch.source_type || "—"} · Cue: ${watch.cue || "UNAVAILABLE"} (${pct(watch.confidence)}) · Tracking: ${watch.tracking_available ? "OK" : "UNAVAILABLE"} · Motion: ${Number(watch.motion_score || 0).toFixed(2)} · Model: ${watch.model_version || "—"}`,
    reminderCountBadge: reminders.length + " configured",
  };
  for (const [id, value] of Object.entries(status)) text(id, value);
  byId("dirArrowBox").style.borderColor = `var(--${t.emergency_stop ? "danger" : (sim !== "STOP" ? "success" : (proposed !== "STOP" ? "warning" : "control-line"))})`;
  badge("telemFreshBadge", connected ? "LIVE" : "STALE", connected ? "ok" : "warn");
  byId("resumeRestEyesBtn").hidden = !mode.rest_eyes_mode;
  badge("commModeBadge", mode.rest_eyes_mode ? "SELECTION PAUSED" : "MODE: " + (mode.layout_mode || "UNKNOWN"),
    mode.rest_eyes_mode ? "warn" : "badge-neutral");
  badge("watchOriginBadge", watch.origin || "UNAVAILABLE", watch.origin === "LIVE" ? "ok" : "warn");
  updateMarkup("reminderList", reminders.length ? reminders.map(r => `<div><strong>${escapeHtml(r.title)}</strong> · Every ${escapeHtml(r.interval_min)} min · ${escapeHtml(r.language)}</div>`).join("")
    : "No reminders configured.");
}

async function refresh() {
  if (inFlight) {
    refreshQueued = true;
    return;
  }
  clearTimeout(refreshTimer);
  inFlight = true;
  try {
    const response = await fetch("/api/state", {cache: "no-store", signal: AbortSignal.timeout(4000)});
    if (response.status === 401) {
      location.replace("/login");
      return;
    }
    if (!response.ok) throw new Error("State unavailable");
    const s = await response.json();
    const session = s.session || {};
    if (session.id !== activeSessionId) {
      activeSessionId = session.id;
      seenRequests.clear();
      seenSafety.clear();
      seenBaseline = false;
      byId("demoArchive").hidden = session.mode !== "demo";
    }
    const counts = s.counts || {};
    const summary = careLanguage === "hi"
      ? `${session.mode === "demo" ? "अभ्यास सत्र" : "देखभाल सत्र"} · ${counts.pending || 0} लंबित · ${counts.resolved || 0} पूर्ण`
      : `${session.mode === "demo" ? "SIMULATED demo" : "Persistent care"} · ${counts.pending || 0} pending · ${counts.acknowledged || 0} acknowledged · ${counts.resolved || 0} resolved`;
    text("sessionSummary", summary);
    const connected = Boolean(s.connection.connected);
    badge("connBadge", connected ? "ASSIST CONNECTED" : "ASSIST OFFLINE", connected ? "ok" : "warn");
    renderSafety(s, s.telemetry);
    renderRequests(s);
    renderSystem(s, s.telemetry, connected);
    seenBaseline = true;
    loaded = true;
    reconnectFailures = 0;
  } catch {
    reconnectFailures += 1;
    badge("connBadge", "CARE RECONNECTING", "warn");
    badge("telemFreshBadge", "STALE", "warn");
    badge("supBadge", "SAFETY DATA STALE", "warn");
    if (!loaded) {
      byId("pendingList").removeAttribute("aria-busy");
      updateMarkup("pendingList", '<p class="empty">Requests are unavailable. Reconnecting automatically.</p>');
    }
  } finally {
    const delay = reconnectFailures ? Math.min(3000, 350 * 2 ** reconnectFailures) : 350;
    inFlight = false;
    refreshTimer = setTimeout(refresh, refreshQueued ? 0 : delay);
    refreshQueued = false;
  }
}

const themeButton = byId("themeToggle");
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  themeButton.textContent = theme === "light" ? "Dark theme" : "Light theme";
  try { localStorage.setItem("argus_care_theme", theme); } catch {}
}
try { setTheme(localStorage.getItem("argus_care_theme") || "dark"); } catch {}
themeButton.addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light"));
byId("languageToggle").addEventListener("click", event => {
  careLanguage = careLanguage === "en" ? "hi" : "en";
  event.currentTarget.textContent = careLanguage === "hi" ? "English" : "हिन्दी";
  event.currentTarget.lang = careLanguage === "hi" ? "en" : "hi";
  text("viewAllRequests", careLanguage === "hi" ? "सभी अनुरोध" : "View all requests");
  refresh();
});
byId("activateSound").addEventListener("click", async event => {
  const button = event.currentTarget;
  try {
    audioContext ||= new (window.AudioContext || window.webkitAudioContext)();
    await audioContext.resume();
    if (alertMode === "OFF") {
      alertSel.value = "ALL";
      saveAlertPref();
    }
    button.textContent = "Sound enabled";
  } catch { showFeedback("Sound is unavailable on this browser.", true); }
});
async function refreshDemoArchive() {
  try {
    const response = await fetch("/api/demo/history", {cache: "no-store", signal: AbortSignal.timeout(4000)});
    if (!response.ok) throw new Error();
    const {archives} = await response.json();
    updateMarkup("demoArchiveList", archives.map(item => `<p class="notice">Ended ${escapeHtml(item.ended_utc)} · ${escapeHtml(item.session_id)}</p>`).join("")
      || '<p class="empty">No completed demo sessions.</p>');
  } catch { text("demoArchiveList", "Demo history unavailable."); }
}
byId("demoArchive").addEventListener("toggle", event => {
  if (event.currentTarget.open) refreshDemoArchive();
});
byId("clearDemoHistory").addEventListener("click", event => {
  if (window.confirm("Clear the list of completed demo sessions? Their databases will be retained in the archive.")) {
    post(event.currentTarget, "/api/demo/history/clear", {confirm: true}, "Demo history cleared.", refreshDemoArchive);
  }
});

if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
refresh();
