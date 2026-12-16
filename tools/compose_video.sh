#!/usr/bin/env bash
# Compose the demo video: title card + 8 real captured frames, each held for the length of its
# narration segment. Frames come from tools/capture_frames.py driving the live app — not mock-ups.
set -euo pipefail

CH="/opt/hermes/tools/chromium-1208/chrome-linux64/chrome"
A=/opt/data/kaggle-aifurgood/artifacts
cd "$A"

echo "1) render title card"
"$CH" --headless --no-sandbox --disable-gpu --hide-scrollbars \
      --window-size=1920,1080 --screenshot="$A/titlecard.png" "file://$A/titlecard.html" 2>&1 | grep -i written || true

echo "2) build one clip per scene (frame held for its narration length)"
mkdir -p clips && rm -f clips/*.mp4

# silent title card, 4.0s
ffmpeg -y -loglevel error -loop 1 -i titlecard.png -f lavfi -i anullsrc=r=44100:cl=stereo \
  -t 2.5 -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -r 25 \
  -vf "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x772432" \
  -c:a aac -b:a 160k -shortest clips/00_title.mp4

i=0
for f in frames/*.png; do
  b=$(basename "$f" .png)
  i=$((i+1))
  wav="voice/${b}.wav"
  [ -f "$wav" ] || { echo "   missing narration for $b"; continue; }
  ffmpeg -y -loglevel error -loop 1 -i "$f" -i "$wav" \
    -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -r 25 \
    -vf "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0xfaf8f5" \
    -filter:a "atempo=1.06" -c:a aac -b:a 160k -shortest "clips/$(printf %02d "$i")_${b}.mp4"
  echo "   clips/$(printf %02d "$i")_${b}.mp4  $(ffprobe -v error -show_entries format=duration -of csv=p=0 "clips/$(printf %02d "$i")_${b}.mp4")s"
done

echo "3) concatenate"
: > clips/list.txt
for f in clips/*.mp4; do echo "file '$PWD/$f'" >> clips/list.txt; done
ffmpeg -y -loglevel error -f concat -safe 0 -i clips/list.txt -c copy furgood_demo.mp4

echo "4) verify"
ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_name,width,height \
        -of default=noprint_wrappers=1 furgood_demo.mp4
echo "duration limit: 180s (YouTube requirement is <= 3 minutes)"
