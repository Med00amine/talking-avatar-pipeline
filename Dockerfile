# Talking-avatar pipeline: MuseTalk 1.5 lip-sync + RealBasicVSR face-region super-resolution.
# Also usable as a RunPod Serverless worker image (see handler.py).
# MuseTalk pinned to commit c7513c27 (checked 2026-12-03). CUDA 11.8 + torch 2.0.1 per upstream README.
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-dev python3-venv git wget ffmpeg libgl1 libglib2.0-0 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* && ln -sf /usr/bin/python3 /usr/bin/python

ARG MUSETALK_SHA=c7513c27150a86d8c11222a5058940269fd06196
WORKDIR /opt
RUN git clone https://github.com/TMElyralab/MuseTalk.git && cd MuseTalk && git checkout ${MUSETALK_SHA}
WORKDIR /opt/MuseTalk

# torch 2.0.1 wheels are built against numpy 1.x, so the MuseTalk env is held to numpy 1.23.5 (upstream pin).
# The constraint is applied per RUN line (not as a global ENV) so the separate venvs below are not affected.
RUN printf 'numpy==1.23.5\nopencv-python==4.9.0.80\n' > /opt/constraints.txt
ARG C=/opt/constraints.txt
RUN PIP_CONSTRAINT=$C pip install --upgrade "pip<24.1" "setuptools<70" wheel
RUN PIP_CONSTRAINT=$C pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
RUN PIP_CONSTRAINT=$C pip install -r requirements.txt
# chumpy (an mmpose dependency) imports pip in setup.py, so it has to build without isolation.
RUN PIP_CONSTRAINT=$C pip install --no-build-isolation chumpy==0.70 \
 && PIP_CONSTRAINT=$C pip install -U openmim \
 && PIP_CONSTRAINT=$C mim install mmengine \
 && PIP_CONSTRAINT=$C mim install "mmcv==2.0.1" \
 && PIP_CONSTRAINT=$C mim install "mmdet==3.1.0" \
 && PIP_CONSTRAINT=$C mim install "mmpose==1.1.0"
RUN PIP_CONSTRAINT=$C pip install "huggingface_hub[cli,hf_transfer]==0.30.2" gdown runpod==1.7.* requests scikit-image

# --- Weights baked into the image (faster cold starts than downloading at boot) ---
# Upstream download_weights.sh points HF_ENDPOINT at a mirror; we use huggingface.co directly.
RUN mkdir -p models/musetalkV15 models/sd-vae models/whisper models/dwpose models/face-parse-bisent \
 && huggingface-cli download TMElyralab/MuseTalk --local-dir models --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth" \
 && huggingface-cli download stabilityai/sd-vae-ft-mse --local-dir models/sd-vae --include "config.json" "diffusion_pytorch_model.bin" \
 && huggingface-cli download openai/whisper-tiny --local-dir models/whisper --include "config.json" "pytorch_model.bin" "preprocessor_config.json" \
 && huggingface-cli download yzd-v/DWPose --local-dir models/dwpose --include "dw-ll_ucoco_384.pth"
# LICENSE FLAG: BiSeNet face-parsing weights (trained on CelebAMask-HQ, non-commercial dataset).
# Used for the proof of concept only; the production plan replaces this mask with MediaPipe Face Mesh (Apache-2.0).
RUN gdown --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models/face-parse-bisent/79999_iter.pth \
 && curl -L https://download.pytorch.org/models/resnet18-5c106cde.pth -o models/face-parse-bisent/resnet18-5c106cde.pth

# SyncNet evaluator (MIT) for LSE-C / LSE-D, in its OWN venv (torch 2.5.1; MuseTalk needs 2.0.1).
# Benchmark only: drop this block from a production worker image.
RUN git clone https://github.com/joonson/syncnet_python.git /opt/syncnet \
 && cd /opt/syncnet && git checkout 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623 \
 && python3 -m venv /opt/syncnet/venv \
 && /opt/syncnet/venv/bin/pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121 \
 && /opt/syncnet/venv/bin/pip install scipy "numpy<2" scenedetect==0.6.7.1 "opencv-python-headless<4.11" python_speech_features==0.6 tqdm \
 && sh download_model.sh

# Face-region super-resolution: RealBasicVSR via MMagic (Apache-2.0), own venv because MMagic pins newer
# diffusers/transformers than MuseTalk. Public weights trained on REDS (CC BY 4.0: commercial use OK with attribution).
RUN python3 -m venv /opt/sr/venv \
 && /opt/sr/venv/bin/pip install "pip<24.1" "setuptools<70" wheel \
 && /opt/sr/venv/bin/pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118 \
 && printf 'numpy<2\nopencv-python<4.11\nopencv-python-headless<4.11\n' > /opt/sr/constraints.txt \
 && PIP_CONSTRAINT=/opt/sr/constraints.txt /opt/sr/venv/bin/pip install -U openmim \
 && PIP_CONSTRAINT=/opt/sr/constraints.txt /opt/sr/venv/bin/mim install mmengine "mmcv==2.0.1" \
 && PIP_CONSTRAINT=/opt/sr/constraints.txt /opt/sr/venv/bin/pip install "mmagic==1.2.0" av \
 && /opt/sr/venv/bin/python -c "from mmagic.apis import MMagicInferencer; MMagicInferencer('realbasicvsr')"

COPY run_poc.sh measure_stability.py enhance_face.py handler.py /opt/poc/
RUN sed -i 's/\r$//' /opt/poc/*.sh /opt/poc/*.py && chmod +x /opt/poc/run_poc.sh
CMD ["python", "-u", "/opt/poc/handler.py"]
