"""RunPod Serverless worker (chunk renderer). Input:
{ "job_id": "...", "chunk_index": 0, "avatar_video_url": "<signed GET>", "audio_url": "<signed GET, 16 kHz wav chunk>",
  "upload_url": "<Supabase signed upload URL (PUT)>" }
PoC simplicity: shells out to MuseTalk per job (reloads models each call, ~10-20 s).
Production: import MuseTalk's Avatar/model code once at module load and cache prepared avatars on a network volume."""
import os, subprocess, tempfile, time, requests, runpod

MT = "/opt/MuseTalk"

def _get(url, path):
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for b in r.iter_content(1 << 20): f.write(b)

def handler(job):
    inp = job["input"]; t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        vid, wav = f"{d}/avatar.mp4", f"{d}/audio.wav"
        _get(inp["avatar_video_url"], vid); _get(inp["audio_url"], wav)
        aid = f"a_{inp['job_id']}_{inp['chunk_index']}"
        with open(f"{d}/cfg.yaml", "w") as f:
            f.write(f'{aid}:\n  preparation: True\n  bbox_shift: 0\n  video_path: "{vid}"\n  audio_clips:\n    out: "{wav}"\n')
        subprocess.run(["rm", "-rf", f"{MT}/results/v15/avatars/{aid}"], check=True)
        subprocess.run(["python", "-m", "scripts.realtime_inference", "--inference_config", f"{d}/cfg.yaml",
                        "--unet_model_path", "models/musetalkV15/unet.pth", "--unet_config", "models/musetalkV15/musetalk.json",
                        "--version", "v15", "--fps", "25", "--batch_size", "20"], cwd=MT, check=True)
        out = f"{MT}/results/v15/avatars/{aid}/vid_output/out.mp4"
        with open(out, "rb") as f:
            r = requests.put(inp["upload_url"], data=f, headers={"Content-Type": "video/mp4", "x-upsert": "true"}, timeout=300)
            r.raise_for_status()
        subprocess.run(["rm", "-rf", f"{MT}/results/v15/avatars/{aid}"])
    return {"job_id": inp["job_id"], "chunk_index": inp["chunk_index"], "seconds": round(time.time() - t0, 2)}

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
