# Demo inputs

The media files themselves are not stored in this repository. Download / regenerate them into `data/`:

| File | Source | License |
|---|---|---|
| `data/avatar_raw.mp4` | "Woman Looking at the Camera" by cottonbro studio, Pexels video 6668620 (2048x1080, 25 fps, 16.6 s): https://www.pexels.com/video/woman-looking-at-the-camera-6668620/ , file `6668620-hd_2048_1080_25fps.mp4` | [Pexels License](https://www.pexels.com/license/): free for commercial use, attribution not required; the unaltered file may not be redistributed or resold as stock, which is why it is not committed here. |
| `data/speech_raw.wav` | Generated from [`script.txt`](script.txt) with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), voice `af_heart`, via `tools/make_speech.py` (28 s) | Apache-2.0 model; the script text is original to this project. |

Download the clip (PowerShell):
```powershell
Invoke-WebRequest https://videos.pexels.com/video-files/6668620/6668620-hd_2048_1080_25fps.mp4 -OutFile data\avatar_raw.mp4
```

The person in the stock clip is a model, not the client's presenter. For a client deliverable, record the presenter
with written consent for synthetic lip-sync use.

## Healthcare demo (burn first aid)

| File | Source | License |
|---|---|---|
| `data/doctor_6130127_1080.mp4` | "A Doctor Posing for the Camera", Pexels video 6130127 (1920x1080, 30 fps, 7.9 s): https://www.pexels.com/video/a-doctor-posing-for-the-camera-6130127/ , file `6130127-hd_1920_1080_30fps.mp4` | Pexels License (as above) |
| `data/speech_burns.wav` | [`script_burns.txt`](script_burns.txt) voiced with Kokoro-82M, voice `am_michael` (48 s): `python tools/make_speech.py samples/script_burns.txt data/speech_burns.wav am_michael` | Apache-2.0 model; original script text following standard first-aid guidance for minor burns |

```powershell
.\run.ps1 -Video data\doctor_6130127_1080.mp4 -Audio data\speech_burns.wav -OutName health
```
