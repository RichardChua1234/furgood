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

const state = { cred: {...CRED.human}, visitor: {...VISITOR.warm}, coach: null, pets: [] };

/* ------------------------------------------------------------------ fairness queue
   There is deliberately no appeal model here. One was trained on the real Pawpularity
   photos and failed honestly: R2 <= 0 for both the 12 published flags and 29 cheap pixel
   features, Spearman ~0.02 — no better than predicting the average. So this gallery does
   not guess which pet a visitor will like. It ranks by a number we actually know: how long
   the pet has waited. Longest wait is featured first, which is also the fairer queue. */
const FLAG_LABELS = {
  focus: "in focus", eyes: "eyes visible", face: "face visible", near: "close-up",
  action: "action shot", accessory: "wearing something", group: "with other pets",
  collage: "collage", human: "with a human", occlusion: "partly hidden", info: "text overlay",
  blur: "blurry",
};

function fairnessQueue(pets) {
  const maxWait = Math.max(1, ...pets.map((p) => p.daysWaiting));
  return pets
    .map((p) => ({ ...p, urgency: p.daysWaiting / maxWait }))
    .sort((a, b) => b.daysWaiting - a.daysWaiting)
    .slice(0, 10);
}

/* ------------------------------------------------------------------ photo coach
   Measurements of the photograph, computed in the visitor's browser on a 64x64 canvas —
   the same arithmetic the NumPy training code does. It reports what the image IS and what
   to fix. It never claims to know how the photo will be received. */
async function loadCoach() {
  try {
    const r = await fetch("models/coach.json");
    if (r.ok) state.coach = await r.json();
  } catch { /* the panel explains itself as unavailable */ }
}

// 192px, not 64: the controlled ground-truth test showed edge energy is flat across blur sigma
// 0..4 at 64px (downscaling removes the frequencies blur destroys), so sharpness was unmeasurable
// at that size. At 192px the measurement recovers the known ordering and passes the gate.
function measureCanvas(img, size = 192) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, size, size);
  const d = g.getImageData(0, 0, size, size).data;
  const lum = new Float64Array(size * size);
  let sum = 0, sum2 = 0;
  for (let i = 0; i < size * size; i++) {
    const r = d[i * 4] / 255, gg = d[i * 4 + 1] / 255, b = d[i * 4 + 2] / 255;
    const v = 0.299 * r + 0.587 * gg + 0.114 * b;
    lum[i] = v; sum += v; sum2 += v * v;
  }
  const n = size * size;
  const mean = sum / n;
  const contrast = Math.sqrt(Math.max(0, sum2 / n - mean * mean));

  let gx = 0, gy = 0;
  for (let y = 0; y < size; y++) for (let x = 0; x < size - 1; x++) gx += Math.abs(lum[y * size + x + 1] - lum[y * size + x]);
  for (let y = 0; y < size - 1; y++) for (let x = 0; x < size; x++) gy += Math.abs(lum[(y + 1) * size + x] - lum[y * size + x]);
  const edge = (gx / (size * (size - 1)) + gy / ((size - 1) * size)) / 2;

  let borderSum = 0, borderN = 0;
  for (let x = 0; x < size; x++) { borderSum += lum[x] + lum[(size - 1) * size + x]; borderN += 2; }
  for (let y = 0; y < size; y++) { borderSum += lum[y * size] + lum[y * size + size - 1]; borderN += 2; }
  const border = borderSum / borderN;
  let diff = 0;
  for (let i = 0; i < n; i++) if (Math.abs(lum[i] - border) > 0.12) diff++;
  const subjectFill = diff / n;

  const q = size / 4;
  let centreSum = 0, centreN = 0;
  for (let y = q; y < size - q; y++) for (let x = q; x < size - q; x++) { centreSum += lum[y * size + x]; centreN++; }

  let dark = 0;
  for (let i = 0; i < n; i++) if (lum[i] < 0.25) dark++;
  return { edge_energy: edge, brightness: mean, contrast, dark_frac: dark / n,
           subject_fill: subjectFill, centre_brightness: centreSum / centreN };
}

async function runCoach() {
  if (!state.coach) await loadCoach();
  const el = document.getElementById("coach-out");
  const c = state.coach;
  if (!c) { el.innerHTML = '<span class="muted">coach thresholds unavailable</span>'; return; }

  const img = document.getElementById("coach-photo");
  const load = () => new Promise((res) => {
    if (img.complete && img.naturalWidth) res(); else { img.onload = res; img.onerror = res; }
  });
  await load();

  const m = measureCanvas(img);
  const t = c.thresholds;
  const py = c.sample.python_measurements;

  // Only measurements that passed the controlled ground-truth test are allowed to give advice.
  // Several failed it the first time round and were dropped from the product rather than
  // reported, so this list is data-driven, not a hardcoded set of nice-sounding tips.
  const validated = new Set(c.measurements_validated || []);
  const RULES = [
    ["edge_energy", "Looks soft — use a sharper frame or steady the camera"],
    ["contrast", "Flat lighting — add a side light for depth"],
    ["brightness", "Underexposed — shoot near a window or lift exposure"],
    ["subject_fill", "Animal is small in frame — move closer so it fills the photo"],
    ["centre_brightness", "Subject sits away from the bright centre — reframe onto the animal"],
  ];
  const fixes = RULES.filter(([k]) => validated.has(k) && m[k] < t[k]).map(([, msg]) => msg);

  const delta = Math.max(...c.measured.map((k) => Math.abs(m[k] - py[k])));
  const score = Math.max(20, 100 - 16 * fixes.length);
  const fmt = (v) => (typeof v === "number" ? v.toFixed(4) : "n/a");
  const rows = c.measured.map((k) =>
    `<tr><td>${k.replace(/_/g, " ")}</td><td>${fmt(m[k])}</td>` +
    `<td class="muted">${fmt(py[k])}</td>` +
    `<td class="muted">${m[k] < t[k] ? "below floor" : "ok"}</td></tr>`).join("");

  el.innerHTML = `
    <table class="measures"><thead><tr><th>measurement</th><th>browser</th><th>python</th><th>vs floor</th></tr></thead>
    <tbody>${rows}</tbody></table>
    <p class="muted">browser vs python agree to within ${delta.toFixed(4)} (canvas resampling differs slightly).
      Both are measurements of the image, not predictions about it.</p>
    <div class="result ${fixes.length ? "neutral" : "good"}">
      <strong>photo readiness ${score}/100</strong> — ${fixes.length} fix${fixes.length === 1 ? "" : "es"} suggested
      ${fixes.length ? `<ul>${fixes.map((f) => `<li>${f}</li>`).join("")}</ul>`
                     : "<div>Nothing to fix — this photo is ready to post.</div>"}
    </div>`;

  document.getElementById("coach-note").textContent =
    `${validated.size} of ${RULES.length} measurements passed the ground-truth gate · ` +
    `floors are percentiles of ${c.photos.toLocaleString()} real shelter photos · 0 server calls`;
}

/* Deterministic placeholder gallery (real Pawpularity photos slot in from data/raw). */
function makePets(n = 24) {
  const memes = ["Biscuit", "Mochi", "Lucky", "Shadow", "Peanut", "Coco", "Ginger", "Tiger",
                 "Dumpling", "Kopi", "Teh", "Milo", "Oyen", "Belang", "Snowy", "Roti"];
  const breeds = ["Local crossbreed", "Domestic shorthair", "Domestic longhair", "Siamese mix"];
  const out = [];
  let seed = 7;
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
  // composition flags kept on each record for future use; the fairness queue does not rank by them
  const FLAGS = ["focus", "eyes", "face", "near", "action", "accessory",
                 "group", "collage", "human", "occlusion", "info", "blur"];
  for (let i = 0; i < n; i++) {
    const flags = {};
    for (const k of FLAGS) flags[k] = rnd() < 0.45 ? 1 : 0;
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
  const featured = fairnessQueue(state.pets);
  const g = document.getElementById("gallery");
  g.innerHTML = featured.map((p, i) => `
    <figure class="pet featured">
      <div class="thumb" aria-hidden="true"><span class="tagline">FEATURED #${i + 1}</span></div>
      <figcaption>
        <strong>${p.name}</strong><span class="muted"> · ${p.breed}</span>
        <div class="bar"><i style="width:${Math.round(p.urgency * 100)}%"></i></div>
        <span class="muted">${p.daysWaiting} days waiting · ${p.shelter}</span>
      </figcaption>
    </figure>`).join("");
  document.getElementById("rank-note").textContent =
    `ranked ${state.pets.length} pets by time waited · longest wait first · 0 server calls · no appeal guessing`;
}

// Honest probability display. A logistic head saturates on extreme inputs, so printing
// "100.0%" would overstate the model's confidence — the calibration table (Brier 0.087)
// is the real accuracy claim, not one number. Floor anything at or above 99% and say so.
function pct(p) {
  return p >= 0.99 ? "≥99% (input saturates the head)" : `${(p * 100).toFixed(1)}%`;
}

async function submitClaim() {
  const d = await FG.claim({account: "visitor-42", action: "share", signals: state.cred});
  renderResult("claim-result", [
    [d.accepted ? "ACCEPTED — sponsor pays 25¢" : "REJECTED — no payout", d.reason],
    ["bot probability", `${pct(d.p_bot)} — decision threshold ${(d.threshold * 100).toFixed(1)}%`],
    ["actions today", `${d.actions_today} of 20 allowed`],
  ], d.accepted ? "good" : "bad");
  loadLedger();
}

async function decideAsk() {
  const d = await FG.ask({session: state.visitor});
  renderResult("ask-result", [
    [d.show_ask ? "SHOW THE ASK" : "HIDE THE ASK", d.note],
    ["probability of donating", pct(d.p_donate)],
    ["if we ask", `suggest ${money(d.suggested_amount_usd)}`],
  ], d.show_ask ? "good" : "neutral");
}

async function buy() {
  const d = await FG.checkout({account: "visitor-42", product: "pet_portrait"});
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
  const d = await FG.ledger(12);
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
  await loadCoach();
  state.pets = makePets(12);
  buildSliders(document.getElementById("claim-signals"), CRED.features, state.cred);
  buildSliders(document.getElementById("visitor-signals"), VISITOR.features, state.visitor);

  document.getElementById("btn-rank").onclick = scoreGallery;
  document.getElementById("btn-coach").onclick = runCoach;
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
    await FG.detect();
    const h = await FG.health();
    const where = h.backend === "browser"
      ? "static build: scoring in your browser"
      : "live service: scoring server-side";
    document.getElementById("model-status").textContent =
      `models: ${h.models.join(", ") || "none"} · trained offline · ${where}`;
  } catch { document.getElementById("model-status").textContent = "scoring unavailable"; }

  scoreGallery();
  loadLedger();
})();
