#!/usr/bin/env bash
# 30-second MuseTalk 1.5 benchmark.  Usage:
#   run_poc.sh /data/avatar_raw.mp4 /data/speech_raw.wav /data/out
# avatar_raw.mp4 : 10-30 s of the presenter, face to camera, mouth mostly closed / neutral, steady light
# speech_raw.wav : ~30 s of speech (TTS or recorded), any sample rate
set -euo pipefail
AVATAR_RAW=$1; SPEECH_RAW=$2; OUT=$3
AVATAR_ID=${AVATAR_ID:-poc_avatar}
BATCH=${BATCH:-20}            # use BATCH=8 on 8 GB cards (RTX 4060)
RES=${RES:-1080}              # 1080 or 2160 (4K base footage required for 2160)
ENHANCE=${ENHANCE:-1}         # 1 = RealBasicVSR face-region SR (1080p/4K tier), 0 = plain MuseTalk
ENCODER=${ENCODER:-libx264}   # h264_nvenc / hevc_nvenc for 4K on GPUs with NVENC (4060, 4090, L40S; not A100/H100)
SR_SEQ=${SR_SEQ:-30}          # RealBasicVSR window; use 15 on 8 GB cards
mkdir -p "$OUT"; cd /opt/MuseTalk

echo "== 1. Normalise inputs"
ffmpeg -y -v error -i "$AVATAR_RAW" -an -vf "fps=25,scale=-2:'min(${RES},ih)'" -c:v libx264 -crf 16 -preset fast "$OUT/avatar_25fps.mp4"
# Loudness-normalised 48 kHz master (for the final mux) + 16 kHz mono copy (model input)
ffmpeg -y -v error -i "$SPEECH_RAW" -af "loudnorm=I=-16:TP=-1.5:LRA=11" -ar 48000 -ac 2 "$OUT/speech_master_48k.wav"
ffmpeg -y -v error -i "$OUT/speech_master_48k.wav" -ar 16000 -ac 1 "$OUT/speech_16k.wav"
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT/speech_16k.wav")
echo "audio duration: ${DUR}s"

cat > "$OUT/realtime.yaml" <<YAML
${AVATAR_ID}:
  preparation: True
  bbox_shift: 0
  video_path: "$OUT/avatar_25fps.mp4"
  audio_clips:
    take_1: "$OUT/speech_16k.wav"
YAML
# Fresh avatar dir, otherwise upstream script stops on an interactive y/n prompt
rm -rf "results/v15/avatars/${AVATAR_ID}"

echo "== 2. Prepare avatar + render (MuseTalk 1.5, fp16)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$OUT/gpu.txt"
T0=$(date +%s.%N)
python -m scripts.realtime_inference \
  --inference_config "$OUT/realtime.yaml" --result_dir "$OUT/results" \
  --unet_model_path models/musetalkV15/unet.pth --unet_config models/musetalkV15/musetalk.json \
  --version v15 --fps 25 --batch_size "$BATCH" 2>&1 | tee "$OUT/musetalk.log"
T1=$(date +%s.%N)
RAW="results/v15/avatars/${AVATAR_ID}/vid_output/take_1.mp4"

echo "== 3. Final encode + mux the 48 kHz master audio"
ffmpeg -y -v error -i "$RAW" -i "$OUT/speech_master_48k.wav" -map 0:v:0 -map 1:a:0 \
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k \
  -shortest -movflags +faststart "$OUT/final_30s_base.mp4"
T2A=$(date +%s.%N)
if [ "$ENHANCE" = "1" ]; then
  echo "== 3b. Face-region super-resolution (RealBasicVSR x4, lower face only)"
  python /opt/poc/enhance_face.py --video "$RAW" --audio "$OUT/speech_master_48k.wav" \
    --coords "results/v15/avatars/${AVATAR_ID}/coords.pkl" --out "$OUT/final_30s.mp4" \
    --encoder "$ENCODER" --max_seq_len "$SR_SEQ"
else
  cp "$OUT/final_30s_base.mp4" "$OUT/final_30s.mp4"
fi
T2=$(date +%s.%N)
echo "enhance step: $(python3 -c "print(round($T2-$T2A,1))") s" | tee "$OUT/enhance_time.txt"

echo "== 4. Lip-sync score (SyncNet LSE-C / LSE-D)"
( cd /opt/syncnet && rm -rf "$OUT/syncnet_tmp" && \
  /opt/syncnet/venv/bin/python run_pipeline.py --videofile "$OUT/final_30s.mp4" --reference poc --data_dir "$OUT/syncnet_tmp" >/dev/null 2>&1 && \
  /opt/syncnet/venv/bin/python run_syncnet.py  --videofile "$OUT/final_30s.mp4" --reference poc --data_dir "$OUT/syncnet_tmp" 2>&1 | tee "$OUT/syncnet.log" ) || echo "syncnet step failed, see logs"

echo "== 5. Identity / flicker check outside the mouth region"
python /opt/poc/measure_stability.py --source "$OUT/avatar_25fps.mp4" --output "$OUT/final_30s.mp4" \
  --coords "results/v15/avatars/${AVATAR_ID}/coords.pkl" | tee "$OUT/stability.txt"

GEN=$(grep -oP 'Total process time of \d+ frames .*?= \K[0-9.]+' "$OUT/musetalk.log" | tail -1 || echo "")
python3 - "$DUR" "$T0" "$T1" "$T2" "${GEN:-0}" <<'PY' | tee "$OUT/summary.txt"
import sys
dur,t0,t1,t2,gen=map(float,sys.argv[1:])
total=t2-t0
print(f"video length          : {dur:.1f} s")
print(f"end-to-end wall clock : {total:.1f} s  (incl. one-time avatar prep + model load)")
print(f"steady-state render   : {gen:.1f} s for UNet+VAE+blend -> RTF {gen/dur:.3f}" if gen else "steady-state render   : see musetalk.log")
for name,p in [("RunPod 4090 $1.34/h",1.34/3600),("RunPod L40S $1.89/h",1.89/3600),("RunPod A100 $2.99/h",2.99/3600)]:
    rtf = (gen or total)/dur
    print(f"{name:22s}: ${rtf*p:.5f} per video-second at the RTF measured on THIS GPU (upper bound; target < $0.01)")
PY
grep -E "AV offset|Min dist|Confidence" "$OUT/syncnet.log" | tee -a "$OUT/summary.txt" || true
echo "(Confidence = LSE-C, higher is better; Min dist = LSE-D, lower is better; |AV offset| should be <= 1 frame)" | tee -a "$OUT/summary.txt"
cat "$OUT/enhance_time.txt" >> "$OUT/summary.txt"
echo "Compare: $OUT/final_30s_base.mp4 (plain MuseTalk) vs $OUT/final_30s.mp4 (enhanced)"
echo "Done -> $OUT/final_30s.mp4"
