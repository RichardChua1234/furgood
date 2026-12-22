"""Deterministic layout check for the generated cards.

A vision model looking at a dark crop invented plausible marketing copy last time, which is worse than
no check. So ask the browser for the actual geometry: every selected element's bounding box, plus
whether the page overflows the intended canvas. If the footer's bottom is past the canvas height, the
text is clipped in the PNG no matter how it reads to an eye.

Run: python tools/check_card_layout.py card2.html 1200 627 ".kicker,h1,.sub,.chip,.panelfoot"
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request

import websocket

PAGE = sys.argv[1] if len(sys.argv) > 1 else "/opt/data/linkedin_furgood/card2.html"
W = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
H = int(sys.argv[3]) if len(sys.argv) > 3 else 627
SELECTORS = sys.argv[4] if len(sys.argv) > 4 else ".kicker,h1,.sub,.chip,.panelfoot"
CHROME = "/opt/hermes/tools/chromium-1208/chrome-linux64/chrome"
PORT = 9377

proc = subprocess.Popen(
    [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
     f"--window-size={W},{H}", f"--remote-debugging-port={PORT}", "--remote-allow-origins=*",
     "--user-data-dir=/tmp/card-check",
     f"file://{PAGE}" if PAGE.startswith("/") else PAGE],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    ws = None
    for _ in range(30):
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
    sock = websocket.create_connection(ws, timeout=30)
    n = 0

    def js(expr):
        nonlocal_holder[0] += 1
        mid = nonlocal_holder[0]
        sock.send(json.dumps({"id": mid, "method": "Runtime.evaluate",
                              "params": {"expression": expr, "returnByValue": True}}))
        while True:
            m = json.loads(sock.recv())
            if m.get("id") == mid:
                return m.get("result", {}).get("result", {}).get("value")

    nonlocal_holder = [0]
    time.sleep(0.6)
    sels = [s.strip() for s in SELECTORS.split(",") if s.strip()]
    out = js("(() => { const sels = %s; const r = {};"
             " for (const s of sels) { const el = document.querySelector(s);"
             "   if (!el) { r[s] = null; continue; }"
             "   const b = el.getBoundingClientRect();"
             "   r[s] = {top: Math.round(b.top), bottom: Math.round(b.bottom),"
             "           left: Math.round(b.left), right: Math.round(b.right),"
             "           text: (el.textContent || '').trim().slice(0, 60)}; }"
             " r['__doc'] = {scrollH: document.documentElement.scrollHeight,"
             "               clientH: document.documentElement.clientHeight,"
             "               scrollW: document.documentElement.scrollWidth};"
             " return r; })()" % json.dumps(sels))

    bad = False
    for s in sels:
        b = out.get(s)
        if b is None:
            print(f"  MISSING {s}")
            bad = True
            continue
        clipped = b["bottom"] > H or b["right"] > W or b["top"] < 0
        print(f"  {'CLIPPED' if clipped else 'ok     '} {s:12s} "
              f"top={b['top']:4d} bottom={b['bottom']:4d} right={b['right']:4d}  {b['text']!r}")
        bad |= clipped
    doc = out["__doc"]
    print(f"  canvas {W}x{H} · document scrollHeight={doc['scrollH']} "
          f"clientHeight={doc['clientH']} scrollWidth={doc['scrollW']}")
    if doc["scrollH"] > H:
        print("  NOTE: content is taller than the canvas — anything past the fold is clipped in the PNG")
    print("LAYOUT OK" if not bad else "LAYOUT HAS CLIPPED ELEMENTS")
    raise SystemExit(0 if not bad else 1)
finally:
    proc.terminate()
