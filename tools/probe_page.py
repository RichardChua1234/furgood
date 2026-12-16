"""Attach to a page, reload it, and print every JS exception and console error it produces.

Used to diagnose why the live page's init() was aborting without rendering anything: a thrown error
during init leaves the button handlers unwired and looks, from the outside, exactly like a dead page.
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
PORT = 9355

proc = subprocess.Popen(
    [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
     f"--remote-debugging-port={PORT}", "--remote-allow-origins=*",
     "--user-data-dir=/tmp/fg-probe", "about:blank"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    ws = None
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list", timeout=2) as r:
                for t in json.loads(r.read()):
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        ws = t["webSocketDebuggerUrl"]
            if ws:
                break
        except Exception:
            pass
        time.sleep(0.5)

    sock = websocket.create_connection(ws, timeout=40)
    ctr = {"n": 0}

    def send(method, **params):
        ctr["n"] += 1
        mid = ctr["n"]
        sock.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(sock.recv())
            if msg.get("id") == mid:
                return msg.get("result", {})

    send("Runtime.enable")
    send("Log.enable")
    send("Page.enable")
    send("Page.navigate", url=URL)

    deadline = time.time() + 12
    while time.time() < deadline:
        try:
            sock.settimeout(max(0.5, deadline - time.time()))
            msg = json.loads(sock.recv())
        except Exception:
            break
        m = msg.get("method")
        if m == "Runtime.exceptionThrown":
            d = msg["params"]["exceptionDetails"]
            print("JS EXCEPTION:", d.get("text"), "|",
                  d.get("exception", {}).get("description", "")[:400])
        elif m == "Runtime.consoleAPICalled" and msg["params"]["type"] in ("error", "warning"):
            args = " ".join(str(a.get("value") or a.get("description")) for a in msg["params"]["args"])
            print("CONSOLE", msg["params"]["type"].upper() + ":", args[:300])
        elif m == "Log.entryAdded" and msg["params"]["entry"]["level"] in ("error", "warning"):
            e = msg["params"]["entry"]
            print("LOG", e["level"].upper() + ":", e.get("text", "")[:300], e.get("url", ""))
    sock.settimeout(10)

    send("Runtime.evaluate", expression="1", returnByValue=True)
    for probe, label in [
        ("typeof runCoach", "runCoach defined"),
        ("!!document.getElementById('btn-coach')", "btn-coach present"),
        ("!!document.getElementById('btn-claim').onclick", "btn-claim wired"),
        ("!!document.getElementById('btn-rank').onclick", "btn-rank wired"),
        ("document.getElementById('model-status').textContent", "model-status pill"),
        ("document.querySelectorAll('#gallery figure').length", "gallery figures"),
    ]:
        ctr["n"] += 1
        sock.send(json.dumps({"id": ctr["n"], "method": "Runtime.evaluate",
                              "params": {"expression": probe, "returnByValue": True}}))
        while True:
            r = json.loads(sock.recv())
            if r.get("id") == ctr["n"]:
                print(f"  {label}: {r.get('result', {}).get('result', {}).get('value')!r}")
                break
finally:
    proc.terminate()
