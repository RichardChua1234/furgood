#!/usr/bin/env bash
# Compose the demo video — robust version.
#
# Why this differs from compose_video.sh: concatenating AAC streams with `-c copy` produced a file
# whose audio the AAC decoder could not cleanly re-read, so any later filter pass (loudnorm)
# destroyed it. Build the two tracks separately instead: video-only clips concatenated with
# `-c copy`, and one continuous WAV built from the narration files, then mux once.
set -euo pipefail

A=/opt/data/kaggle-aifurgood/artifacts
CH="/opt/hermes/tools/chromium-1208/chrome-linux64/chrome"
SPEED=1.06          # narration pace-up so the whole video stays well under the 3-minute limit
LEAD=2.5            # silent title card length
FPS=25
cd "$A"
rm -rf vbuild && mkdir -p vbuild

echo "1) title card + frame list"
[ -f titlecard.png ] || "$CH" --headless --no-sandbox --disable-gpu --hide-scrollbars \
  --window-size=1920,1080 --screenshot="$A/titlecard.png" "file://$A/titlecard.html" >/dev/null 2>&1

echo "2) per-scene durations from the narration"
: > vbuild/durations.txt
for wav in voice/*.wav; do
  b=$(basename "$wav" .wav)
  raw=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$wav")
  d=$(awk -v r="$raw" -v s="$SPEED" 'BEGIN{printf "%.3f", r/s}')
  echo "$b $d" >> vbuild/durations.txt
  echo "   $b ${d}s"
done

echo "3) video track (stills, exact durations, no audio)"
# title card
ffmpeg -y -loglevel error -loop 1 -i titlecard.png -t "$LEAD" \
  -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -r $FPS \
  -vf "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x772432" \
  vbuild/v00.mp4
: > vbuild/vlist.txt; echo "file '$PWD/vbuild/v00.mp4'" >> vbuild/vlist.txt
n=0
while read -r b d; do
  n=$((n+1))
  src="frames/${b}.png"
  [ -f "$src" ] || { echo "   !! missing $src"; continue; }
  ffmpeg -nostdin -y -loglevel error -loop 1 -i "$src" -t "$d" \
    -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -r $FPS \
    -vf "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0xfaf8f5" \
    "vbuild/v$(printf %02d "$n").mp4"
  echo "file '$PWD/vbuild/v$(printf %02d "$n").mp4'" >> vbuild/vlist.txt
done < vbuild/durations.txt
ffmpeg -y -loglevel error -f concat -safe 0 -i vbuild/vlist.txt -c copy vbuild/video.mp4

echo "4) audio track (lead silence + narration, paced)"
: > vbuild/alist.txt
ffmpeg -y -loglevel error -f lavfi -i anullsrc=r=44100:cl=stereo -t "$LEAD" -c:a pcm_s16le vbuild/a00.wav
echo "file '$PWD/vbuild/a00.wav'" >> vbuild/alist.txt
while read -r b d; do
  ffmpeg -nostdin -y -loglevel error -i "voice/${b}.wav" -filter:a "atempo=$SPEED" -ar 44100 -ac 2 \
    -c:a pcm_s16le "vbuild/a_${b}.wav"
  echo "file '$PWD/vbuild/a_${b}.wav'" >> vbuild/alist.txt
done < vbuild/durations.txt
ffmpeg -y -loglevel error -f concat -safe 0 -i vbuild/alist.txt -c copy vbuild/audio.wav

echo "5) mux + normalise once"
ffmpeg -y -loglevel error -i vbuild/video.mp4 -i vbuild/audio.wav \
  -af "loudnorm=I=-16:TP=-1.5:LRA=11" -c:v copy -c:a aac -b:a 160k -shortest furgood_demo.mp4

echo "6) verify"
ffprobe -v error -show_entries format=duration,size -of default=noprint_wrappers=1 furgood_demo.mp4
ffmpeg -hide_banner -i furgood_demo.mp4 -af volumedetect -f null - 2>&1 | grep -E "mean_volume|max_volume"
