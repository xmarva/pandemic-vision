FROM python:3.12-slim

# System libraries OpenCV needs
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# On x86 replace "cpu" with a CUDA version, for example "cu126", to use an NVIDIA GPU
ARG TORCH=cpu
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/${TORCH} -r requirements.txt

COPY configs configs
COPY pandemic_vision pandemic_vision

ENTRYPOINT ["python", "-m", "pandemic_vision", "--no-window"]
