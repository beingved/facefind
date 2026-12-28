# Hugging Face Spaces (Docker SDK) image. Also runs anywhere: docker build -t facefind . && docker run -p 7860:7860 facefind
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TORCH_HOME=/app/.torch OMP_NUM_THREADS=2

# HF Spaces run as user 1000
RUN useradd -m -u 1000 user
WORKDIR /app

RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-deps facenet-pytorch==2.6.0
COPY requirements.txt .
RUN grep -v facenet-pytorch requirements.txt | pip install -r /dev/stdin

COPY --chown=user . .

# Bake the model weights into the image so the first visitor doesn't wait for a download.
RUN python -c "from facenet_pytorch import InceptionResnetV1 as M; M(pretrained='vggface2'); M(pretrained='casia-webface')"

# Build the LFW gallery at image-build time if it isn't committed (about 25-40 min on 2 CPUs).
RUN if [ ! -f gallery/meta.json ]; then \
      python scripts/build_gallery.py --download --min-images 1 && \
      python scripts/evaluate.py --images data/lfw --sizes 0,100000 && \
      rm -rf data ; \
    fi \
 && chown -R user:user /app

USER user
EXPOSE 7860
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "7860"]
