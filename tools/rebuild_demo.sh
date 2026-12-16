#!/usr/bin/env bash
# One-shot rebuild of the demo video, end to end and reproducible:
#   1. narrate every segment with the Sogni CLI
#   2. start the real FastAPI service
#   3. capture frames by driving that service over Chrome DevTools Protocol
#   4. compose the MP4 (video track from the stills, audio track from the narration) and verify
#
# The frames are evidence: they are screenshots of the live app answering real requests.
# Re-run this after changing the app and the video re-derives from the running system.
set -euo pipefail

REPO=/opt/data/kaggle-aifurgood
A="$REPO/artifacts"
# resolve the interpreter at runtime — never bake an absolute tool path into a script
PY=$(ls -d /opt/hermes/tools/python-3.14*/bin/python3 2>/dev/null | head -1)
[ -n "$PY" ] || PY=$(command -v python3)
EXTRA_PATH=/opt/data/home/.npm-global/bin
CH=/opt/hermes/tools/chromium-1208/chrome-linux64/chrome
LEAD=2.5
TARGET=172          # seconds of narration+title to aim for; hard limit is 180
FPS=25

export PATH="$PATH:$EXTRA_PATH"
export PYTHONPATH=/opt/data/pylibs:$REPO/src
cd "$A"

echo "=== 1. narration ==="
mkdir -p voice
# Idempotent: re-record only when a segment is missing, so a rebuild is quick and cheap.
NEED=$("$PY" -c "import json;print(len(json.load(open('narration.json'))))")
HAVE=$(ls voice/*.wav 2>/dev/null | wc -l)
if [ "$HAVE" -ge "$NEED" ] && [ "${FORCE_NARRATION:-0}" != "1" ]; then
  echo "  reusing $HAVE cached segments (FORCE_NARRATION=1 to re-record)"
else
rm -f voice/*.wav
"$PY" - <<'EOF'
import json, pathlib, shutil, subprocess
segs = json.loads(open("narration.json").read())
cli = shutil.which("sogni-agent-hermes") or "/opt/data/home/.npm-global/bin/sogni-agent-hermes"
for name, text in segs:
    out = f"voice/{name}.wav"
    subprocess.run([cli, "--speech", "--speech-voice", "ryan", "-o", out, text],
                   capture_output=True, text=True, timeout=600, check=False)
    p = pathlib.Path(out)
    print(f"  {name:26s} {'OK ' + str(p.stat().st_size) if p.exists() else 'FAIL'}")
EOF
fi

echo "=== 2. service ==="
pkill -f "uvicorn app.server:app" 2>/dev/null || true
sleep 1
cd "$REPO"
"$PY" -m uvicorn app.server:app --host 127.0.0.1 --port 8080 --log-level warning &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
cd "$A"
for i in $(seq 1 40); do
  if "$PY" -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/api/health',timeout=2).status==200 else 1)" 2>/dev/null; then
    echo "  /api/health OK"; break
  fi
  sleep 0.5
done

echo "=== 3. capture frames from the live app ==="
"$PY" "$REPO/tools/capture_frames.py"

echo "=== 4. title card ==="
[ -f titlecard.png ] || "$CH" --headless --no-sandbox --disable-gpu --hide-scrollbars \
  --window-size=1920,1080 --screenshot="$A/titlecard.png" "file://$A/titlecard.html" >/dev/null 2>&1
ls -la titlecard.png

echo "=== 5. compose ==="
# pace the narration so the finished video lands near TARGET without ever risking the 180s cap
RAW=$("$PY" - <<'EOF'
import glob, json, subprocess
tot = 0.0
for f in sorted(glob.glob("voice/*.wav")):
    tot += float(subprocess.run(["ffprobe","-v","error","-show_entries","format=duration",
                                 "-of","csv=p=0",f], capture_output=True, text=True).stdout or 0)
json.dump(tot, open("voice/total.json", "w"))
print(tot)
EOF
)
SPEED=$(awk -v r="$RAW" -v t="$TARGET" -v l="$LEAD" 'BEGIN{s=r/(t-l); if(s<1.05)s=1.05; printf "%.4f", s}')
echo "  narration ${RAW}s -> pace ${SPEED}x (target ${TARGET}s)"

rm -rf vbuild && mkdir -p vbuild
: > vbuild/durations.txt
for wav in voice/*.wav; do
  b=$(basename "$wav" .wav)
  raw=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$wav")
  d=$(awk -v r="$raw" -v s="$SPEED" 'BEGIN{printf "%.3f", r/s}')
  echo "$b $d" >> vbuild/durations.txt
done
echo "  scenes:"; sed 's/^/    /' vbuild/durations.txt

# only frame the segments we have both a frame and a narration for, in narration order
: > vbuild/alist.txt
"$PY" - <<'EOF'
import json, pathlib
segs = json.loads(open("narration.json").read())
durs = dict(l.split() for l in open("vbuild/durations.txt").read().strip().split("\n"))
for name, _ in segs:
    f = pathlib.Path("frames") / f"{name}.png"
    if not f.exists():
        print(f"  !! no frame for {name}")
EOF

ffmpeg -nostdin -y -loglevel error -loop 1 -i titlecard.png -t "$LEAD" \
  -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -r $FPS \
  -vf "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x772432" \
  vbuild/v00.mp4
: > vbuild/vlist.txt; echo "file '$PWD/vbuild/v00.mp4'" >> vbuild/vlist.txt
n=0
while read -r b d; do
  n=$((n+1))
  src="frames/${b}.png"
  [ -f "$src" ] || continue
  ffmpeg -nostdin -y -loglevel error -loop 1 -i "$src" -t "$d" \
    -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -r $FPS \
    -vf "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0xfaf8f5" \
    "vbuild/v$(printf %02d "$n").mp4"
  echo "file '$PWD/vbuild/v$(printf %02d "$n").mp4'" >> vbuild/vlist.txt
done < vbuild/durations.txt
ffmpeg -nostdin -y -loglevel error -f concat -safe 0 -i vbuild/vlist.txt -c copy vbuild/video.mp4

ffmpeg -nostdin -y -loglevel error -f lavfi -i anullsrc=r=44100:cl=stereo -t "$LEAD" -c:a pcm_s16le vbuild/a00.wav
: > vbuild/alist.txt; echo "file '$PWD/vbuild/a00.wav'" >> vbuild/alist.txt
while read -r b d; do
  [ -f "frames/${b}.png" ] || continue
  ffmpeg -nostdin -y -loglevel error -i "voice/${b}.wav" -filter:a "atempo=$SPEED" -ar 44100 -ac 2 \
    -c:a pcm_s16le "vbuild/a_${b}.wav"
  echo "file '$PWD/vbuild/a_${b}.wav'" >> vbuild/alist.txt
done < vbuild/durations.txt
ffmpeg -nostdin -y -loglevel error -f concat -safe 0 -i vbuild/alist.txt -c copy vbuild/audio.wav

ffmpeg -nostdin -y -loglevel error -i vbuild/video.mp4 -i vbuild/audio.wav \
  -af "loudnorm=I=-16:TP=-1.5:LRA=11" -c:v copy -c:a aac -b:a 160k -shortest furgood_demo.mp4

echo "=== 6. verify ==="
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 furgood_demo.mp4)
ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_name,width,height \
  -of default=noprint_wrappers=1 furgood_demo.mp4
ffmpeg -hide_banner -i furgood_demo.mp4 -af volumedetect -f null - 2>&1 | grep -E "mean_volume|max_volume"
awk -v d="$DUR" 'BEGIN{ if (d<=180) printf "  PASS duration %.1fs <= 180s (margin %.1fs)\n", d, 180-d;
                         else printf "  FAIL duration %.1fs exceeds 180s\n", d }'
