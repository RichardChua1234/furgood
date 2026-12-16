"""Verify the live GitHub Pages build actually works, in a real browser, over the public internet.

Checking that a URL returns 200 proves a file is on a CDN. It does not prove the demo functions. This
opens the deployed page in headless Chromium, waits for the app, confirms it detected NO server (so it
is running the browser-side evaluator), exercises the claim gate and the photo coach, and asserts the
DOM actually rendered verdicts.

Run: python tools/verify_live.py [url]
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request

import websocket

URL = sys.argv[1] if len(sys.argv) > 1 else "https://richardchua1234.github.io/furgood/"
CHROME = "/opt/hermes/tools/chromium-1208/chrome-linux64/chrome"
PORT = 9344


class CDP:
    def __init__(self, ws_url: str):
        self.ws = websocket.create_connection(ws_url, timeout=40)
        self.id = 0

    def send(self, method: str, **params) -> dict:
        self.id += 1
        self.ws.send(json.dumps({"id": self.id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def js(self, expr: str):
        r = self.send("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if r.get("exceptionDetails"):
            raise RuntimeError(r["exceptionDetails"].get("text", "JS error"))
        return r.get("result", {}).get("value")


def http_code(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            return r.status
    except Exception as e:
        return getattr(e, "code", 0) or 0


def main() -> int:
    for attempt in range(20):
        code = http_code(URL)
        if code == 200:
            print(f"HTTP {code}  {URL}")
            break
        print(f"  not ready (HTTP {code}) — waiting for the Pages build…")
        time.sleep(15)
    else:
        print("live URL never returned 200")
        return 1

    for asset in ("models/coach.json", "models/credibility.json", "api.js", "img/coach_sample.jpg"):
        print(f"  HTTP {http_code(URL + asset)}  {asset}")

    chrome = subprocess.Popen(
        [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
         f"--remote-debugging-port={PORT}", "--remote-allow-origins=*",
         "--user-data-dir=/tmp/fg-live", "--window-size=1280,800", URL],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ws_url = None
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list", timeout=2) as r:
                    for t in json.loads(r.read()):
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ws_url:
            print("could not attach to Chromium")
            return 1

        cdp = CDP(ws_url)
        cdp.send("Runtime.enable")
        for _ in range(40):
            if cdp.js("typeof FG !== 'undefined'"):
                break
            time.sleep(0.5)

        api_present = cdp.js("FG.detect()")
        print(f"\nserver detected by the live page: {api_present}  (false = browser-side scoring)")

        status = cdp.js("document.getElementById('model-status').textContent")
        print(f"model-status pill: {status!r}")

        verdict = cdp.js("""FG.claim({account: 'live-check',
            action: 'share',
            signals: {events_last_24h: 3, distinct_devices: 1, actions_per_minute: 0.4,
                      ua_is_headless: 0, fingerprint_entropy: 6.1, account_age_days: 180,
                      time_since_signup_s: 15552000, captcha_solved_ms: 900,
                      invite_accept_rate: 0.6, similar_text_ratio: 0.2,
                      referral_chain_depth: 1, night_hours_ratio: 0.3}})""")
        print(f"claim (genuine supporter): accepted={verdict['accepted']} p_bot={verdict['p_bot']} "
              f"reason={verdict['reason']!r} paid={verdict['paid_cents']}c")

        ask = cdp.js("""FG.ask({session: {pages_viewed: 9, seconds_on_page: 190, viewed_pet_profile: 1,
            returning_visitor: 1, prior_donations: 2, appeal_score_of_pet: 0.72, referral_social: 1,
            referral_email: 0, is_mobile: 1, hour_of_day_evening: 1, story_read_to_end: 1}})""")
        print(f"ask (engaged visitor): show_ask={ask['show_ask']} p_donate={ask['p_donate']}")

        # exercise the real UI, not just the functions
        cdp.js("document.getElementById('btn-claim').click()")
        time.sleep(1.0)
        print(f"\nclaim panel rendered: {str(cdp.js('document.getElementById(\"claim-result\").innerText'))[:120]!r}")

        cdp.js("document.getElementById('btn-coach').click()")
        for _ in range(40):
            if (cdp.js("document.getElementById('coach-out').innerHTML.length") or 0) > 200:
                break
            time.sleep(0.5)
        print(f"coach panel rendered: {cdp.js('document.getElementById(\"coach-out\").innerText.length')} chars")

        cdp.js("document.getElementById('btn-rank').click()")
        time.sleep(0.5)
        print(f"gallery note: {cdp.js('document.getElementById(\"rank-note\").textContent')!r}")

        figures = cdp.js("document.querySelectorAll('#gallery figure').length") or 0
        wired = cdp.js("!!document.getElementById('btn-claim').onclick")
        print(f"init sanity: gallery figures={figures} btn-claim wired={wired}  "
              f"(a thrown init leaves both empty and looks like a dead page)")
        if figures < 3 or not wired:
            print("\nLIVE DEMO FAILED: the app's init() did not complete -- UI is not wired")
            return 1

        ok = (api_present is False and verdict["accepted"] is True
              and ask["show_ask"] is True
              and "ACCEPTED" in (cdp.js('document.getElementById("claim-result").innerText') or ""))
        print("\n" + ("LIVE DEMO VERIFIED — it scores, decides and renders in the visitor's browser"
                      if ok else "LIVE DEMO FAILED a check"))
        return 0 if ok else 1
    finally:
        chrome.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
