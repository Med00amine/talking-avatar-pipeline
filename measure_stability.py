"""Identity / flicker check for MuseTalk output.
MuseTalk only repaints the lower face, so pixels OUTSIDE the lower half of each face box should match the
source footage up to encoding noise. We report PSNR there (identity anchor) and the mean frame-to-frame change
inside the lower-face box relative to the source (flicker ratio, ~1.0 = no added flicker).
Source frames are cycled forward-then-backward, exactly like MuseTalk's frame_list_cycle;
coords.pkl is already saved in that cycled order (len = 2 x source frames)."""
import argparse, pickle, cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--source"); ap.add_argument("--output"); ap.add_argument("--coords")
a = ap.parse_args()

def frames(p):
    cap = cv2.VideoCapture(p); out = []
    while True:
        ok, f = cap.read()
        if not ok: break
        out.append(f)
    return out

src, out = frames(a.source), frames(a.output)
coords = pickle.load(open(a.coords, "rb"))
cyc_f = src + src[::-1]; cyc_c = list(coords)
assert len(cyc_c) == len(cyc_f), f"coords ({len(cyc_c)}) vs cycled frames ({len(cyc_f)}) mismatch"
psnrs, d_out, d_src = [], [], []
prev_o = prev_s = None
for i, o in enumerate(out):
    s = cyc_f[i % len(cyc_f)]; x1, y1, x2, y2 = [int(v) for v in cyc_c[i % len(cyc_c)]]
    if x2 <= x1 or y2 <= y1:  # MuseTalk placeholder: no face found in this source frame
        prev_o = prev_s = None; continue
    if o.shape != s.shape: o = cv2.resize(o, (s.shape[1], s.shape[0]))
    mask = np.ones(s.shape[:2], bool); ym = y1 + int(0.38 * (y2 - y1))  # covers MuseTalk + enhance zones
    mask[max(ym, 0):max(y2 + 20, 0), max(x1 - 10, 0):x2 + 10] = False  # exclude lower face + margin
    mse = np.mean((o[mask].astype(np.float32) - s[mask].astype(np.float32)) ** 2)
    psnrs.append(99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse))
    lo_o = o[max(ym,0):y2, max(x1,0):x2].astype(np.float32); lo_s = s[max(ym,0):y2, max(x1,0):x2].astype(np.float32)
    if prev_o is not None and prev_o.shape == lo_o.shape and prev_s.shape == lo_s.shape:
        d_out.append(np.mean(np.abs(lo_o - prev_o))); d_src.append(np.mean(np.abs(lo_s - prev_s)))
    prev_o, prev_s = lo_o, lo_s
print(f"frames compared                : {len(out)}")
print(f"PSNR outside mouth region (dB) : mean {np.mean(psnrs):.2f}, min {np.min(psnrs):.2f}  (>= 40 dB = identical up to encoding)")
if d_out:
    print(f"lower-face temporal change     : output {np.mean(d_out):.2f} vs source {np.mean(d_src):.2f}  "
          f"(ratio {np.mean(d_out)/max(np.mean(d_src),1e-6):.2f}; speech naturally adds motion, watch for spikes)")
    print(f"worst single-frame jump        : {np.max(d_out):.2f}")
