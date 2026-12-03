"""Temporal face-region super-resolution for MuseTalk output (1080p / 4K tier).

MuseTalk generates the lower face at 256x256 and resizes it into the face box, so on HD frames the mouth
is soft. This script:
  1. crops the face box from every output frame (boxes from MuseTalk's coords.pkl, cycled like MuseTalk does),
     normalises each crop to 256x256 and writes them as one clip;
  2. runs RealBasicVSR x4 (Apache-2.0 code, recurrent = temporally stable) on that clip in a separate venv;
  3. pastes the 1024x1024 result back at native resolution, only over the lower face, with a feathered mask.
Everything outside the mouth region stays the client's real footage.

LICENSE NOTE: RealBasicVSR code is Apache-2.0; the public weights were trained on REDS, which is released under
CC BY 4.0 (commercial use allowed with attribution). Retraining on the client's own 4K footage is an optional
quality upgrade, not a licensing requirement.

Usage: python enhance_face.py --video in.mp4 --audio master.wav --coords coords.pkl --out out.mp4 [--encoder libx264]
"""
import argparse, os, pickle, subprocess, tempfile, cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--video"); ap.add_argument("--audio"); ap.add_argument("--coords"); ap.add_argument("--out")
ap.add_argument("--encoder", default="libx264")            # h264_nvenc / hevc_nvenc on 4090, L40S, RTX 4060
ap.add_argument("--sr_python", default="/opt/sr/venv/bin/python")
ap.add_argument("--max_seq_len", type=int, default=30)     # lower on 8 GB cards
a = ap.parse_args()
C = 256

cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 25
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
coords = list(pickle.load(open(a.coords, "rb")))
boxes = [tuple(int(v) for v in coords[i % len(coords)]) for i in range(len(frames))]
valid = [b[2] > b[0] and b[3] > b[1] for b in boxes]

tmp = tempfile.mkdtemp()
crops_path, sr_path = f"{tmp}/crops.mp4", f"{tmp}/crops_x4.mp4"
w = cv2.VideoWriter(f"{tmp}/crops_raw.avi", cv2.VideoWriter_fourcc(*"FFV1"), fps, (C, C))
for f, b, ok in zip(frames, boxes, valid):
    crop = f[b[1]:b[3], b[0]:b[2]] if ok else np.zeros((C, C, 3), np.uint8)
    w.write(cv2.resize(crop, (C, C), interpolation=cv2.INTER_AREA))
w.release()
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f"{tmp}/crops_raw.avi", "-c:v", "libx264", "-crf", "10",
                "-pix_fmt", "yuv420p", crops_path], check=True)

sr_code = (
    "import sys; from mmagic.apis import MMagicInferencer; "
    "ed = MMagicInferencer('realbasicvsr', extra_parameters={'max_seq_len': int(sys.argv[3])}); "
    "ed.infer(video=sys.argv[1], result_out_dir=sys.argv[2])")
subprocess.run([a.sr_python, "-c", sr_code, crops_path, sr_path, str(a.max_seq_len)], check=True)

cap = cv2.VideoCapture(sr_path); sr = []
while True:
    ok, f = cap.read()
    if not ok: break
    sr.append(f)
assert len(sr) >= len(frames) - 1, f"SR returned {len(sr)} frames for {len(frames)}"

h, wd = frames[0].shape[:2]
enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{wd}x{h}",
    "-r", str(fps), "-i", "-", "-i", a.audio, "-map", "0:v", "-map", "1:a", "-c:v", a.encoder,
    *(["-crf", "16", "-preset", "medium"] if a.encoder == "libx264" else ["-cq", "19", "-preset", "p5"]),
    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", a.out],
    stdin=subprocess.PIPE)
for i, (f, b, ok) in enumerate(zip(frames, boxes, valid)):
    if ok and i < len(sr):
        x1, y1, x2, y2 = b; bw, bh = x2 - x1, y2 - y1
        patch = cv2.resize(sr[i], (bw, bh), interpolation=cv2.INTER_AREA)
        m = np.zeros((bh, bw), np.float32)
        m[int(bh * 0.45):, int(bw * 0.08):int(bw * 0.92)] = 1.0   # lower face only (MuseTalk's edit zone)
        k = max(3, (min(bw, bh) // 12) | 1)
        m = cv2.GaussianBlur(m, (k, k), 0)[..., None]
        roi = f[y1:y2, x1:x2].astype(np.float32)
        f[y1:y2, x1:x2] = (m * patch.astype(np.float32) + (1 - m) * roi).astype(np.uint8)
    enc.stdin.write(f.tobytes())
enc.stdin.close(); enc.wait()
print(f"enhanced {len(frames)} frames -> {a.out}")
