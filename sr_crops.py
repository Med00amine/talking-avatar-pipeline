"""Chunked RealBasicVSR x4 for a clip of face crops (runs inside /opt/sr/venv).

MMagic's built-in video inferencer stacks every input and output frame in RAM (about 9 GB of float32 for a
30 s clip of 256 px crops upscaled to 1024 px), which gets the container OOM-killed on a 16 GB machine. This
streams the clip instead: frames are read, upscaled and written in windows of --seq frames, and each window is
preceded by --overlap already-seen frames so the recurrent model starts every window with warmed-up state
(those warm-up outputs are discarded), which avoids visible seams between windows.

Usage: sr_crops.py in.mp4 out.avi [--seq 15] [--overlap 4]
"""
import argparse, cv2, numpy as np, torch
from mmagic.apis import MMagicInferencer
from mmagic.utils import tensor2img

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--seq", type=int, default=15); ap.add_argument("--overlap", type=int, default=4)
a = ap.parse_args()

inf = MMagicInferencer("real_basicvsr").inferencer
model = getattr(inf, "model", None) or inf.inferencer.model
model.eval()
dev = next(model.parameters()).device

cap = cv2.VideoCapture(a.inp)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f[:, :, ::-1].copy())  # BGR -> RGB, as MMagic's video loader does
n = len(frames)
h, w = frames[0].shape[:2]
writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"FFV1"), fps, (w * 4, h * 4))

done = 0
with torch.no_grad():
    for s in range(0, n, a.seq):
        warm = min(a.overlap, s)
        clip = np.stack(frames[s - warm:s + a.seq])                      # T,H,W,3 uint8 RGB
        x = torch.from_numpy(clip).permute(0, 3, 1, 2).float().unsqueeze(0) / 255.0  # 1,T,3,H,W
        y = model(inputs=x.to(dev), mode="tensor").cpu()
        for t in range(warm, y.size(1)):
            writer.write(tensor2img(y[:, t]).astype(np.uint8))
            done += 1
        del x, y
        torch.cuda.empty_cache()
        print(f"\rSR {done}/{n} frames", end="", flush=True)
writer.release()
print(f"\nsuper-resolved {done} frames -> {a.out}")
