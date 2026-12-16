/* Fur Good — front-end logic.
   All scoring in this file runs in the browser: the models are linear, so a dot product is the
   whole inference path. No model API is called, so inference costs nothing per visitor. */

const CRED = {
  features: ["events_last_24h", "distinct_devices", "actions_per_minute", "ua_is_headless",
             "fingerprint_entropy", "account_age_days", "time_since_signup_s", "captcha_solved_ms",
             "invite_accept_rate", "similar_text_ratio", "referral_chain_depth", "night_hours_ratio"],
  human: {events_last_24h: 3, distinct_devices: 1, actions_per_minute: 0.4, ua_is_headless: 0,
          fingerprint_entropy: 6.2, account_age_days: 240, time_since_signup_s: 900000,
          captcha_solved_ms: 2400, invite_accept_rate: 0.55, similar_text_ratio: 0.05,
          referral_chain_depth: 1, night_hours_ratio: 0.25},
  bot:   {events_last_24h: 34, distinct_devices: 9, actions_per_minute: 14.5, ua_is_headless: 1,
          fingerprint_entropy: 1.1, account_age_days: 0, time_since_signup_s: 20,
          captcha_solved_ms: 90, invite_accept_rate: 0.02, similar_text_ratio: 0.82,
          referral_chain_depth: 6, night_hours_ratio: 0.71},
};

const VISITOR = {
  features: ["pages_viewed", "seconds_on_page", "viewed_pet_profile", "returning_visitor",
             "prior_donations", "appeal_score_of_pet", "referral_social", "referral_email",
             "is_mobile", "hour_of_day_evening", "story_read_to_end"],
  warm: {pages_viewed: 9, seconds_on_page: 190, viewed_pet_profile: 1, returning_visitor: 1,
         prior_donations: 2, appeal_score_of_pet: 0.72, referral_social: 1, referral_email: 0,
         is_mobile: 1, hour_of_day_evening: 1, story_read_to_end: 1},
  cold: {pages_viewed: 1, seconds_on_page: 6, viewed_pet_profile: 0, returning_visitor: 0,
         prior_donations: 0, appeal_score_of_pet: 0.35, referral_social: 0, referral_email: 0,
         is_mobile: 1, hour_of_day_evening: 0, story_read_to_end: 0},
};

const LABELS = {
  events_last_24h: ["actions in last 24h", 0, 50, 1],
  distinct_devices: ["distinct devices", 1, 20, 1],
  actions_per_minute: ["actions / minute", 0, 30, 0.5],
  ua_is_headless: ["headless browser", 0, 1, 1],
  fingerprint_entropy: ["fingerprint entropy", 0, 9, 0.1],
  account_age_days: ["account age (days)", 0, 1500, 10],
  time_since_signup_s: ["seconds since signup", 0, 1000000, 1000],
  captcha_solved_ms: ["captcha solve (ms)", 20, 8000, 20],
  invite_accept_rate: ["invite accept rate", 0, 1, 0.01],
  similar_text_ratio: ["duplicate text ratio", 0, 1, 0.01],
  referral_chain_depth: ["referral chain depth", 0, 20, 1],
  night_hours_ratio: ["night-hours ratio", 0, 1, 0.01],
  pages_viewed: ["pages viewed", 1, 40, 1],
  seconds_on_page: ["seconds on page", 1, 900, 5],
  viewed_pet_profile: ["viewed a pet profile", 0, 1, 1],
  returning_visitor: ["returning visitor", 0, 1, 1],
  prior_donations: ["prior donations", 0, 10, 1],
  appeal_score_of_pet: ["appeal of pet viewed", 0, 1, 0.01],
  referral_social: ["came from social", 0, 1, 1],
  referral_email: ["came from email", 0, 1, 1],
  is_mobile: ["mobile device", 0, 1, 1],
  hour_of_day_evening: ["evening visit", 0, 1, 1],
  story_read_to_end: ["read the story to the end", 0, 1, 1],
};

const state = { cred: {...CRED.human}, visitor: {...VISITOR.warm}, appeal: null, pets: [] };

/* ---------------------------------------------------------------- appeal model */
async function loadAppeal() {
  try {
    const r = await fetch("models/appeal.json");
    if (r.ok) state.appeal = await r.json();
  } catch { /* fall back to the documented heuristic below */ }
}

function dot(m, f) {
  let z = m.intercept;
  m.features.forEach((k, i) => { z += ((Number(f[k]) - m.scaler_mean[i]) / m.scaler_scale[i]) * m.coef[i]; });
  return 1 / (1 + Math.exp(-z));
}

/* Fallback until the trained appeal model is exported from the Pawnpularity photo records:
   a transparent weighted sum over the 12 published composition flags. */
const FALLBACK_FLAGS = {
  focus: 0.72, eyes: 1.10, face: 0.94, near: 0.55, action: 0.34, accessory: 0.18,
  group: 0.12, collage: -0.42, human: 0.16, occlusion: -0.38, info: -0.26, blur: -0.88,
};
const FLAG_LABELS = {
  focus: "in focus", eyes: "eyes visible", face: "face visible", near: "close-up",
  action: "action shot", accessory: "wearing something", group: "with other pets",
  collage: "collage", human: "with a human", occlusion: "partly hidden", info: "text overlay",
  blur: "blurry",
};

function appealScore(pet) {
  if (state.appeal) {
    const flags = pet.flags;
    let z = state.appeal.intercept;
    state.appeal.features.forEach((k, i) => { z += flags[k] * state.appeal.coef[i]; });
    return 1 / (1 + Math.exp(-z));
  }
  // logistic mapping so the scores spread out instead of piling up at the top of the range
  let z = -0.55;
  for (const [k, w] of Object.entries(FALLBACK_FLAGS)) z += w * pet.flags[k];
  return 1 / (1 + Math.exp(-z));
}

/* Deterministic placeholder gallery (real Pawpularity photos slot in from data/raw). */
function makePets(n = 24) {
  const memes = ["Biscuit", "Mochi", "Lucky", "Shadow", "Peanut", "Coco", "Ginger", "Tiger",
                 "Dumpling", "Kopi", "Teh", "Milo", "Oyen", "Belang", "Snowy", "Roti"];
  const breeds = ["Local crossbreed", "Domestic shorthair", "Domestic longhair", "Siamese mix"];
  const out = [];
  let seed = 7;
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
  for (let i = 0; i < n; i++) {
    const flags = {};
    for (const k of Object.keys(FALLBACK_FLAGS)) flags[k] = rnd() < (FALLBACK_FLAGS[k] > 0 ? 0.55 : 0.22) ? 1 : 0;
    out.push({
      id: `P-${1000 + i}`,
      name: memes[i % memes.length],
      breed: breeds[i % breeds.length],
      shelter: ["SPCA Selangor", "PAWS Animal Welfare", "Second Chance Shelter"][i % 3],
      flags,
      daysWaiting: 6 + Math.floor(rnd() * 180),
    });
  }
  return out;
}

/* ---------------------------------------------------------------- ui helpers */
function buildSliders(container, spec, store) {
  container.innerHTML = "";
  for (const key of spec) {
    const [label, min, max, step] = LABELS[key];
    const row = document.createElement("label");
    row.className = "slider";
    row.innerHTML = `<span class="k">${label}</span>
      <input type="range" min="${min}" max="${max}" step="${step}" value="${store[key]}" data-key="${key}">
      <output>${store[key]}</output>`;
    const input = row.querySelector("input");
    input.addEventListener("input", (e) => {
      store[key] = Number(e.target.value);
      row.querySelector("output").textContent = e.target.value;
    });
    container.appendChild(row);
  }
}

function refreshSliders(container, store) {
  container.querySelectorAll("input").forEach((i) => {
    i.value = store[i.dataset.key];
    i.parentElement.querySelector("output").textContent = store[i.dataset.key];
  });
}

const money = (n) => `S$${Number(n).toFixed(2)}`;

/* ---------------------------------------------------------------- actions */
async function scoreGallery() {
  const scored = state.pets.map((p) => ({ ...p, appeal: appealScore(p) }));
  scored.sort((a, b) => b.appeal - a.appeal);
  const g = document.getElementById("gallery");
  g.innerHTML = scored.map((p, i) => `
    <figure class="pet ${i < 10 ? "featured" : ""}">
      <div class="thumb" aria-hidden="true">${i < 10 ? '<span class="tagline">FEATURED</span>' : ''}</div>
      <figcaption>
        <strong>${p.name}</strong><span class="muted"> · ${p.breed}</span>
        <div class="bar"><i style="width:${Math.round(p.appeal * 100)}%"></i></div>
        <span class="muted">appeal ${(p.appeal * 100).toFixed(0)}% · ${p.daysWaiting}d waiting · ${p.shelter}</span>
      </figcaption>
    </figure>`).join("");
  document.getElementById("rank-note").textContent =
    `ranked ${scored.length} pets in your browser · top 10 featured · 0 server calls`;
}

async function submitClaim() {
  const r = await fetch("/api/claim", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({account: "visitor-42", action: "share", signals: state.cred}),
  });
  const d = await r.json();
  renderResult("claim-result", [
    [d.accepted ? "ACCEPTED — sponsor pays 25¢" : "REJECTED — no payout", d.reason],
    ["bot probability", `${(d.p_bot * 100).toFixed(1)}% — decision threshold ${(d.threshold * 100).toFixed(1)}%`],
    ["actions today", `${d.actions_today} of 20 allowed`],
  ], d.accepted ? "good" : "bad");
  loadLedger();
}

async function decideAsk() {
  const r = await fetch("/api/ask", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({session: state.visitor}),
  });
  const d = await r.json();
  renderResult("ask-result", [
    [d.show_ask ? "SHOW THE ASK" : "HIDE THE ASK", d.note],
    ["probability of donating", `${(d.p_donate * 100).toFixed(1)}%`],
    ["if we ask", `suggest ${money(d.suggested_amount_usd)}`],
  ], d.show_ask ? "good" : "neutral");
}

async function buy() {
  const r = await fetch("/api/checkout", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({account: "visitor-42", product: "pet_portrait"}),
  });
  const d = await r.json();
  renderResult("buy-result", [
    ["receipt", d.receipt],
    ["charged", `${money((d.charged_cents / 100).toFixed(2))} (${d.currency})`],
    ["real money moved", d.notice],
  ], "good");
  loadLedger();
}

function renderResult(id, rows, tone) {
  document.getElementById(id).innerHTML =
    `<div class="verdict ${tone}">${rows.map(([k, v]) =>
      `<div><span class="k">${k}</span><span class="v">${v}</span></div>`).join("")}</div>`;
}

async function loadLedger() {
  const d = await (await fetch("/api/ledger?limit=12")).json();
  document.getElementById("ledger-body").innerHTML = d.entries.map((e) => `
    <tr><td>${e.at.slice(11, 19)}</td><td>${e.kind}</td><td>${money(e.amount_sgd)}</td>
        <td>${e.beneficiary}</td><td class="muted">${e.detail}</td></tr>`).join("")
    || `<tr><td colspan="5" class="muted">no entries yet — submit a claim above</td></tr>`;
  document.getElementById("totals").textContent = d.totals.length
    ? d.totals.map((t) => `${t.kind}: ${money(t.amount_sgd)} (${t.count})`).join(" · ")
    : "ledger empty";
}

/* ---------------------------------------------------------------- boot */
(async function init() {
  await loadAppeal();
  state.pets = makePets(12);
  buildSliders(document.getElementById("claim-signals"), CRED.features, state.cred);
  buildSliders(document.getElementById("visitor-signals"), VISITOR.features, state.visitor);

  document.getElementById("btn-rank").onclick = scoreGallery;
  document.getElementById("btn-claim").onclick = submitClaim;
  document.getElementById("btn-ask").onclick = decideAsk;
  document.getElementById("btn-buy").onclick = buy;
  document.getElementById("btn-refresh").onclick = loadLedger;
  document.querySelectorAll("[data-preset]").forEach((b) => b.onclick = () => {
    Object.assign(state.cred, CRED[b.dataset.preset]);
    refreshSliders(document.getElementById("claim-signals"), state.cred);
  });
  document.querySelectorAll("[data-preset-visitor]").forEach((b) => b.onclick = () => {
    Object.assign(state.visitor, VISITOR[b.dataset.presetVisitor]);
    refreshSliders(document.getElementById("visitor-signals"), state.visitor);
  });

  try {
    const h = await (await fetch("/api/health")).json();
    document.getElementById("model-status").textContent = `models: ${h.models.join(", ") || "none"} · trained offline, served as JSON`;
  } catch { document.getElementById("model-status").textContent = "API offline"; }

  scoreGallery();
  loadLedger();
})();
