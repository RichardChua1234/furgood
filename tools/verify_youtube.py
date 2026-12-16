"""Verify the uploaded YouTube video: is it public, and is its duration within the 3-minute cap?

HTTP 200 only proves a page exists. The competition rejects anything over 3 minutes, so the duration
has to be read from the actual player.

Run: python tools/verify_youtube.py [video_id]
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request

import websocket

VID = sys.argv[1] if len(sys.argv) > 1 else "Yvij03fa4Qk"
URL = f"https://www.youtube.com/watch?v={VID}"
CHROME = "/opt/hermes/tools/chromium-1208/chrome-linux64/chrome"
PORT = 9366
CAP_S = 180

with urllib.request.urlopen(f"https://www.youtube.com/oembed?url=https://youtu.be/{VID}&format=json",
                            timeout=20) as r:
    meta = json.loads(r.read())
print(f"title:  {meta['title']!r}")
print(f"author: {meta['author_name']!r}")
print(f"public: yes (oEmbed answered; a private video does not)")

proc = subprocess.Popen(
    [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--mute-audio",
     f"--remote-debugging-port={PORT}", "--remote-allow-origins=*",
     "--user-data-dir=/tmp/yt-check", URL],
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

    def js(expr, timeout=30):
        ctr["n"] += 1
        sock.send(json.dumps({"id": ctr["n"], "method": "Runtime.evaluate",
                              "params": {"expression": expr, "returnByValue": True,
                                         "awaitPromise": True}}))
        deadline = time.time() + timeout
        while time.time() < deadline:
            m = json.loads(sock.recv())
            if m.get("id") == ctr["n"]:
                res = m.get("result", {}).get("result", {})
                return res.get("value")
        return None

    duration = None
    for _ in range(40):
        duration = js("(() => { const v = document.querySelector('video');"
                      " return v && isFinite(v.duration) ? v.duration : null; })()", timeout=5)
        if duration:
            break
        time.sleep(1)

    if not duration:
        print("\ncould not read the player duration (headless player did not load)")
        raise SystemExit(2)

    m, s = divmod(round(duration), 60)
    print(f"duration: {m}:{s:02d}  ({duration:.1f}s)")
    ok = duration <= CAP_S
    print(f"cap: {CAP_S}s  ->  {'PASS' if ok else 'FAIL — over the 3-minute limit'}")
    raise SystemExit(0 if ok else 1)
finally:
    proc.terminate()
