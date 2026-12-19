# syntax=docker/dockerfile:1.7
# Multi-stage production container for Shobdo v1.0 offline 4-modality Bangla Edge-AI.
# Models are mounted read-only at /models rather than baked into the image.

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv

COPY pyproject.toml README.md LICENSE ./
COPY shobdo ./shobdo
COPY shobdo_norm ./shobdo_norm
COPY shobdo_voice ./shobdo_voice
COPY shobdo_sense ./shobdo_sense
COPY shobdo_ear ./shobdo_ear
COPY shobdo_read ./shobdo_read
COPY shobdo_interp ./shobdo_interp
COPY shobdo_pulse ./shobdo_pulse
COPY shobdo_embed ./shobdo_embed
COPY shobdo_guard ./shobdo_guard
COPY shobdo_clear ./shobdo_clear
COPY shobdo_echo ./shobdo_echo
COPY shobdo_bridge ./shobdo_bridge
COPY shobdo_vibe ./shobdo_vibe
COPY shobdo_rank ./shobdo_rank
COPY shobdo_v3 ./shobdo_v3
COPY bench ./bench

RUN /opt/venv/bin/pip install --no-cache-dir ".[onnx]"

FROM python:3.12-slim AS builder-v3-asr

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv

COPY pyproject.toml README.md LICENSE ./
COPY shobdo ./shobdo
COPY shobdo_norm ./shobdo_norm
COPY shobdo_voice ./shobdo_voice
COPY shobdo_sense ./shobdo_sense
COPY shobdo_ear ./shobdo_ear
COPY shobdo_read ./shobdo_read
COPY shobdo_interp ./shobdo_interp
COPY shobdo_pulse ./shobdo_pulse
COPY shobdo_embed ./shobdo_embed
COPY shobdo_guard ./shobdo_guard
COPY shobdo_clear ./shobdo_clear
COPY shobdo_echo ./shobdo_echo
COPY shobdo_bridge ./shobdo_bridge
COPY shobdo_vibe ./shobdo_vibe
COPY shobdo_rank ./shobdo_rank
COPY shobdo_v3 ./shobdo_v3
COPY bench ./bench

RUN /opt/venv/bin/pip install --no-cache-dir ".[serve,v3-asr]"

FROM python:3.12-slim AS runtime-v3-asr

LABEL org.opencontainers.image.title="shobdo-v3-asr" \
      org.opencontainers.image.description="Shobdo v3.5 Flagship & Mobile Bangla ASR server (faster-whisper + CTranslate2 + Starlette)" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/muhib-karim/shobdo"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    SHOBDO_MODELS_DIR="/models" \
    HF_HOME="/cache/hf" \
    OMP_NUM_THREADS="1"

COPY --from=builder-v3-asr /opt/venv /opt/venv

RUN groupadd --system --gid 10001 shobdo \
    && useradd --system --uid 10001 --gid shobdo --home-dir /app --shell /usr/sbin/nologin shobdo \
    && mkdir -p /app /models /cache/hf \
    && chown -R shobdo:shobdo /app /cache/hf

WORKDIR /app

VOLUME ["/models", "/cache/hf"]
EXPOSE 8080

USER shobdo

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python3", "-c", "import sys, urllib.request\nfor path in ('/health', '/v1/health', '/'):\n    try:\n        with urllib.request.urlopen('http://127.0.0.1:8080' + path, timeout=3) as resp:\n            if 200 <= resp.status < 300:\n                sys.exit(0)\n    except Exception:\n        pass\nsys.exit(1)"]

CMD ["shobdo", "serve", "--models-dir", "/models", "--host", "0.0.0.0", "--port", "8080"]

FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="shobdo" \
      org.opencontainers.image.description="Clean-room Apache-2.0 four-modality offline Bangla Edge-AI server (Voice, Sense, Ear, Read)" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/muhib-karim/shobdo"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    SHOBDO_MODELS_DIR="/models" \
    OMP_NUM_THREADS="1"

COPY --from=builder /opt/venv /opt/venv

RUN groupadd --system --gid 10001 shobdo \
    && useradd --system --uid 10001 --gid shobdo --home-dir /app --shell /usr/sbin/nologin shobdo \
    && mkdir -p /app /models \
    && chown -R shobdo:shobdo /app

WORKDIR /app

VOLUME ["/models"]
EXPOSE 8080

USER shobdo

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python3", "-c", "import sys, urllib.request\nfor path in ('/health', '/v1/health', '/'):\n    try:\n        with urllib.request.urlopen('http://127.0.0.1:8080' + path, timeout=3) as resp:\n            if 200 <= resp.status < 300:\n                sys.exit(0)\n    except Exception:\n        pass\nsys.exit(1)"]

CMD ["shobdo", "serve", "--models-dir", "/models", "--host", "0.0.0.0", "--port", "8080"]
