FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HF_HOME=/models \
    HUGGINGFACE_HUB_CACHE=/models/hub \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_OFFLINE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:${PATH}

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && pip freeze > /opt/requirements-freeze.txt

WORKDIR /app
# Image that contains /opt/llama/llama-completion and llama-tokenize.
ARG LLAMA_IMAGE=llama-cuda:local
COPY --from=${LLAMA_IMAGE} /opt/llama/ /opt/llama/
ENV PATH=/opt/llama:${PATH}
COPY app /app/app
COPY static /app/static
COPY transcribe.py /app/transcribe.py

EXPOSE 8765
ENTRYPOINT ["python", "-m", "app.main"]
