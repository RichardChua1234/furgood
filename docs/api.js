/* Fur Good — API layer with two interchangeable backends.
 *
 * WHY THIS EXISTS
 * ---------------
 * The full system is a FastAPI service (`app/server.py`) with a SQLite ledger. That is the reference
 * implementation and it is what the screenshots of a running server show. But a submission that must
 * stay online through a two-month judging window should not depend on one container staying up.
 *
 * So this file talks to the server when a server is there, and otherwise evaluates the *same exported
 * models* in the browser and keeps the ledger in localStorage. Both paths run the identical arithmetic:
 * the logistic dot product from `site/models/*.json`, the same decision thresholds, the same reason
 * strings. `tools/compare_backends.py` sends identical inputs down both paths and diffs the verdicts,
 * so "the same" is a tested claim rather than a comment.
 *
 * The ledger difference is stated in the UI: a server ledger is shared and durable, a browser ledger
 * lives in this visitor's browser. Neither takes real money.
 */
window.FG = (function () {
  const LS_KEY = "furgood_ledger_v1";
  const SPONSOR_CENTS_PER_ACTION = 25;
  const PREMIUM_PRICE_CENTS = 200;
  const DAILY_ACTION_CAP = 20;

  const modelCache = {};
  let live = null;                 // null = unknown, true = server present, false = static build
  const mode = () => (live === false ? "browser" : live === true ? "server" : "unknown");

  const readLedger = () => {
    try { return JSON.parse(localStorage.getItem(LS_KEY) || "[]"); } catch { return []; }
  };
  const writeLedger = (rows) => {
    try { localStorage.setItem(LS_KEY, JSON.stringify(rows)); } catch { /* private mode */ }
  };
  const usd = (c) => Math.round(c) / 100;

  async function model(name) {
    if (!modelCache[name]) {
      const r = await fetch("models/" + name + ".json", { cache: "no-store" });
      if (!r.ok) throw new Error("model " + name + " missing");
      modelCache[name] = await r.json();
    }
    return modelCache[name];
  }

  /* the entire inference path: a standardised dot product through a logistic link */
  function score(m, features) {
    let z = m.intercept;
    m.features.forEach((k, i) => {
      z += ((Number(features[k]) - m.scaler_mean[i]) / m.scaler_scale[i]) * m.coef[i];
    });
    return 1 / (1 + Math.exp(-z));
  }

  async function detect() {
    if (live !== null) return live;
    try {
      const r = await fetch("/api/health", { cache: "no-store" });
      live = r.ok && (r.headers.get("content-type") || "").includes("json");
    } catch { live = false; }
    return live;
  }

  /** server first, browser fallback — same shape either way */
  async function call(path, body, local) {
    if (await detect()) {
      try {
        const r = await fetch(path, body === undefined
          ? { cache: "no-store" }
          : { method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify(body) });
        if (r.ok) return await r.json();
      } catch { /* fall through to the local path */ }
      live = false;
    }
    return local();
  }

  /* ------------------------------------------------------------------ local implementations */
  function record(rows, kind, account, cents, beneficiary, detail) {
    rows.unshift({
      at: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
      kind, account, amount_sgd: usd(cents), beneficiary, detail,
    });
    return rows;
  }

  function actionsToday(rows, account) {
    const cut = Date.now() - 86400000;
    return rows.filter((r) => r.account === account && r.kind === "sponsor_action"
      && Date.parse(r.at) > cut).length;
  }

  async function localHealth() {
    return { ok: true, models: Object.keys(modelCache).length ? Object.keys(modelCache)
      : ["coach", "credibility", "propensity"], backend: "browser" };
  }

  async function localClaim(body) {
    const m = await model("credibility");
    const p_bot = score(m, body.signals);
    const rows = readLedger();
    const today = actionsToday(rows, body.account);
    const capped = today >= DAILY_ACTION_CAP;
    const accepted = p_bot < m.threshold && !capped;
    if (accepted) {
      record(rows, "sponsor_action", body.account, SPONSOR_CENTS_PER_ACTION,
             "PetFinder.my shelter pool",
             body.action + " verified (p_bot=" + p_bot.toFixed(3) + ")");
      writeLedger(rows);
    }
    return {
      accepted,
      p_bot: Number(p_bot.toFixed(4)),
      threshold: m.threshold,
      reason: capped ? "daily action cap reached"
        : !accepted ? "looks automated — not billed to a sponsor"
        : "verified human action",
      paid_cents: accepted ? SPONSOR_CENTS_PER_ACTION : 0,
      actions_today: today + (accepted ? 1 : 0),
      backend: "browser",
    };
  }

  async function localAsk(body) {
    const m = await model("propensity");
    const p = score(m, body.session);
    const show = p >= m.threshold;
    return {
      show_ask: show,
      p_donate: Number(p.toFixed(4)),
      threshold: m.threshold,
      suggested_amount_usd: p < 0.6 ? 9.0 : 25.0,
      note: show ? "high-intent visitor" : "low intent — don't interrupt them",
      backend: "browser",
    };
  }

  async function localCheckout(body) {
    const rows = readLedger();
    record(rows, "premium_sale", body.account, PREMIUM_PRICE_CENTS, "PetFinder.my shelter pool",
           "sandbox checkout: " + body.product);
    writeLedger(rows);
    const rid = Math.random().toString(36).slice(2, 10).toUpperCase();
    return {
      status: "paid (sandbox)",
      charged_cents: PREMIUM_PRICE_CENTS,
      currency: "SGD",
      receipt: "SANDBOX-" + rid,
      notice: "Simulated payment. No real money moves; no card fields are collected or stored.",
      backend: "browser",
    };
  }

  async function localLedger(limit) {
    const rows = readLedger();
    const totals = {};
    rows.forEach((r) => {
      const t = totals[r.kind] || (totals[r.kind] = { kind: r.kind, amount_sgd: 0, count: 0 });
      t.amount_sgd = Number((t.amount_sgd + r.amount_sgd).toFixed(2));
      t.count += 1;
    });
    return {
      entries: rows.slice(0, Math.min(limit || 50, 500)),
      totals: Object.values(totals),
      backend: "browser",
    };
  }

  async function localPayouts() {
    const rows = readLedger().filter((r) => r.amount_sgd > 0);
    const by = {};
    rows.forEach((r) => {
      const b = by[r.beneficiary] || (by[r.beneficiary] = { name: r.beneficiary, amount_sgd: 0, contributions: 0 });
      b.amount_sgd = Number((b.amount_sgd + r.amount_sgd).toFixed(2));
      b.contributions += 1;
    });
    const list = Object.values(by);
    const total = list.reduce((s, b) => s + b.amount_sgd, 0);
    list.forEach((b) => { b.share_pct = Number((100 * b.amount_sgd / Math.max(1, total)).toFixed(1)); });
    return { period: "current", beneficiaries: list, total_sgd: Number(total.toFixed(2)),
             note: "Simulated payout report — the shape a shelter treasurer would actually receive.",
             backend: "browser" };
  }

  return {
    mode,
    detect,
    score,
    model,
    claim: (body) => call("/api/claim", body, () => localClaim(body)),
    ask: (body) => call("/api/ask", body, () => localAsk(body)),
    checkout: (body) => call("/api/checkout", body, () => localCheckout(body)),
    ledger: (limit) => call("/api/ledger?limit=" + (limit || 50), undefined, () => localLedger(limit)),
    payouts: () => call("/api/payouts", undefined, localPayouts),
    health: () => call("/api/health", undefined, localHealth),
    resetLocalLedger: () => { writeLedger([]); },
  };
})();
