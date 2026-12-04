"""Generate the demo speech track with Kokoro-82M (Apache-2.0 code and weights).
Setup (any OS, CPU is fine): pip install torch kokoro soundfile
Usage: python tools/make_speech.py samples/script.txt data/speech_raw.wav"""
import sys, numpy as np, soundfile as sf
from kokoro import KPipeline
text = open(sys.argv[1], encoding="utf-8").read().strip()
pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
chunks = [a for _, _, a in pipe(text, voice="af_heart", speed=1.0)]
gap = np.zeros(int(24000 * 0.25), np.float32)
audio = np.concatenate([np.concatenate([np.asarray(c, np.float32), gap]) for c in chunks])
sf.write(sys.argv[2], audio, 24000)
print("seconds:", len(audio) / 24000)
