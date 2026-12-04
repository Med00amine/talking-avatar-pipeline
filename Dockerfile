# Stage 3 of 3: model weights + pipeline scripts (final image avatar-poc:musetalk15).
# Build all three stages with build.ps1 (Windows) or build.sh (Linux/macOS).
# Also usable as a RunPod Serverless worker image (see handler.py).
ARG BASE=avatar-poc:tools
FROM ${BASE}
WORKDIR /opt/MuseTalk

# --- Weights baked into the image (faster cold starts than downloading at boot) ---
# Upstream download_weights.sh points HF_ENDPOINT at a mirror; we use huggingface.co directly.
# One layer per model so a flaky connection only re-downloads the file that failed; each download retries 5 times.
COPY docker/hfget.sh /usr/local/bin/hfget
RUN sed -i 's/\r$//' /usr/local/bin/hfget && chmod +x /usr/local/bin/hfget \
 && mkdir -p models/musetalkV15 models/sd-vae models/whisper models/dwpose models/face-parse-bisent
RUN hfget TMElyralab/MuseTalk --local-dir models --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"
RUN hfget stabilityai/sd-vae-ft-mse --local-dir models/sd-vae --include "config.json" "diffusion_pytorch_model.bin"
RUN hfget openai/whisper-tiny --local-dir models/whisper --include "config.json" "pytorch_model.bin" "preprocessor_config.json"
RUN hfget yzd-v/DWPose --local-dir models/dwpose --include "dw-ll_ucoco_384.pth"
# LICENSE FLAG: BiSeNet face-parsing weights (trained on CelebAMask-HQ, non-commercial dataset).
# Used for the proof of concept only; the production plan replaces this mask with MediaPipe Face Mesh (Apache-2.0).
RUN gdown --retries 5 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models/face-parse-bisent/79999_iter.pth \
 && curl -fL --retry 5 https://download.pytorch.org/models/resnet18-5c106cde.pth -o models/face-parse-bisent/resnet18-5c106cde.pth

# S3FD face detector used by MuseTalk's preprocessing (otherwise fetched at run time on every container start).
RUN mkdir -p /root/.cache/torch/hub/checkpoints \
 && curl -fL --retry 8 --retry-all-errors -C - https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth \
      -o /root/.cache/torch/hub/checkpoints/s3fd-619a316812.pth \
 && python -c "import torch; torch.load('/root/.cache/torch/hub/checkpoints/s3fd-619a316812.pth', map_location='cpu')"

COPY run_poc.sh measure_stability.py enhance_face.py sr_crops.py handler.py /opt/poc/
RUN sed -i 's/\r$//' /opt/poc/*.sh /opt/poc/*.py && chmod +x /opt/poc/run_poc.sh
CMD ["python", "-u", "/opt/poc/handler.py"]
