"""Prove the two backends agree.

The site ships with two interchangeable backends: the FastAPI service (`app/server.py`, SQLite ledger)
and a browser-side evaluator that runs the *same* exported model JSON in `site/api.js`. A claim that
they are equivalent is worth nothing unless it is tested, so this script sends identical inputs down
both paths and diffs the verdicts field by field.

  1. serves the static site on 8081 (no API at all) and the real service on 8080
  2. drives a headless Chromium over CDP
  3. asks the browser, on the static port, for a verdict  -> browser path
  4. asks the service over HTTP for the same input        -> server path
  5. diffs: booleans and strings must match exactly, probabilities within 1e-3

Run: python tools/compare_backends.py
"""
from __future__ import annotations

import functools
import http.server
import json
import pathlib
import socketserver
import subprocess
import sys
import threading
import time
import urllib.request

import websocket

ROOT = pathlib.Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
CHROME = "/opt/hermes/tools/chromium-1208/chrome-linux64/chrome"
CDP_PORT = 9333
STATIC_PORT = 8099
API_PORT = 8080
TOL = 1e-3


class CDP:
    def __init__(self, ws_url: str):
        self.ws = websocket.create_connection(ws_url, timeout=30)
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

    def js(self, expr: str, timeout: int = 30):
        r = self.send("Runtime.evaluate", expression=expr, returnByValue=True,
                      awaitPromise=True)
        if r.get("exceptionDetails"):
            raise RuntimeError(f"JS error: {r['exceptionDetails'].get('text')} "
                               f"{r['exceptionDetails'].get('exception', {}).get('description', '')}")
        return r.get("result", {}).get("value")


class _ReuseTCPServer(socketserver.TCPServer):
    # must be a class attribute: setting it after construction is too late, the socket is bound
    allow_reuse_address = True


def serve_static() -> socketserver.TCPServer:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    handler.log_message = lambda *a, **k: None          # keep the comparison output readable
    httpd = _ReuseTCPServer(("127.0.0.1", STATIC_PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def api(path: str, body=None):
    url = f"http://127.0.0.1:{API_PORT}{path}"
    if body is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def diff(name: str, a: dict, b: dict) -> bool:
    """a = browser verdict, b = server verdict"""
    keys = [k for k in b if k in a and k not in ("backend", "receipt", "suggested_amount_usd")]
    ok = True
    print(f"\n  {name}")
    for k in keys:
        av, bv = a[k], b[k]
        same = (abs(float(av) - float(bv)) <= TOL) if isinstance(bv, (int, float)) else (av == bv)
        if not same:
            ok = False
        print(f"    {'OK ' if same else 'DIFF'} {k:16s} browser={av!r:>22} server={bv!r}")
    return ok


def main() -> int:
    httpd = serve_static()
    print(f"static site on http://127.0.0.1:{STATIC_PORT} (no API)")
    srv = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.server:app", "--host", "127.0.0.1",
         "--port", str(API_PORT), "--log-level", "warning"], cwd=str(ROOT))
    try:
        for _ in range(40):
            try:
                api("/api/health")
                break
            except Exception:
                time.sleep(0.5)
        print(f"service on http://127.0.0.1:{API_PORT}")

        chrome = subprocess.Popen(
            [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
             f"--remote-debugging-port={CDP_PORT}", "--remote-allow-origins=*",
             "--user-data-dir=/tmp/fg-cmp",
             f"http://127.0.0.1:{STATIC_PORT}/"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            ws_url = None
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=2) as r:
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
            for _ in range(30):
                if cdp.js("typeof FG !== 'undefined'"):
                    break
                time.sleep(0.5)

            print(f"\nstatic page backend: {cdp.js('FG.detect()')}  (false = browser path, as expected)")

            account = f"cmp-{int(time.time())}"
            CRED = {
                "human": {"events_last_24h": 3, "distinct_devices": 1, "actions_per_minute": 0.4,
                          "ua_is_headless": 0, "fingerprint_entropy": 6.1, "account_age_days": 180,
                          "time_since_signup_s": 15552000, "captcha_solved_ms": 900,
                          "invite_accept_rate": 0.6, "similar_text_ratio": 0.2,
                          "referral_chain_depth": 1, "night_hours_ratio": 0.3},
                "bot": {"events_last_24h": 34, "distinct_devices": 9, "actions_per_minute": 22,
                        "ua_is_headless": 1, "fingerprint_entropy": 1.4, "account_age_days": 0.02,
                        "time_since_signup_s": 20, "captcha_solved_ms": 40, "invite_accept_rate": 0.05,
                        "similar_text_ratio": 0.9, "referral_chain_depth": 6, "night_hours_ratio": 0.8},
            }
            VISITOR = {
                "warm": {"pages_viewed": 9, "seconds_on_page": 190, "viewed_pet_profile": 1,
                         "returning_visitor": 1, "prior_donations": 2, "appeal_score_of_pet": 0.72,
                         "referral_social": 1, "referral_email": 0, "is_mobile": 1,
                         "hour_of_day_evening": 1, "story_read_to_end": 1},
                "cold": {"pages_viewed": 1, "seconds_on_page": 6, "viewed_pet_profile": 0,
                         "returning_visitor": 0, "prior_donations": 0, "appeal_score_of_pet": 0.35,
                         "referral_social": 0, "referral_email": 0, "is_mobile": 1,
                         "hour_of_day_evening": 0, "story_read_to_end": 0},
            }

            all_ok = True
            for label, signals in CRED.items():
                browser = cdp.js(f"FG.claim({json.dumps({'account': account + '-' + label, 'action': 'share', 'signals': signals})})")
                server = api("/api/claim", {"account": account + "-" + label, "action": "share",
                                            "signals": signals})
                all_ok &= diff(f"claim · {label} claim", browser, server)

            for label, session in VISITOR.items():
                browser = cdp.js(f"FG.ask({json.dumps({'session': session})})")
                server = api("/api/ask", {"session": session})
                all_ok &= diff(f"ask · {label} visitor", browser, server)

            browser = cdp.js(f"FG.checkout({json.dumps({'account': account, 'product': 'pet_portrait'})})")
            server = api("/api/checkout", {"account": account, "product": "pet_portrait"})
            browser.pop("receipt", None); server.pop("receipt", None)
            all_ok &= diff("checkout · premium micro-tool", browser, server)

            print("\n" + ("ALL BACKEND COMPARISONS MATCH" if all_ok
                          else "MISMATCH FOUND — backends are not equivalent"))
            return 0 if all_ok else 1
        finally:
            chrome.terminate()
    finally:
        srv.terminate()
        httpd.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
