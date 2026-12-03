# Math-Core gRPC Microservice Dockerfile (CUDA 12.1 + Python 3.11)
# Base: nvidia/cuda:12.1.0-runtime-ubuntu22.04 (GPU passthrough enabled)
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Install Python 3.11, pip, and system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        curl \
        ca-certificates \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-venv \
        python3.11-dev \
        python3-pip \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && python3.11 -m pip install --no-cache-dir --upgrade pip \
    && rm -rf /var/lib/apt/lists/*

# Install grpc_health_probe for Docker HEALTHCHECK
ARG GRPC_HEALTH_PROBE_VERSION=v0.4.25
RUN curl -fsSL -o /usr/local/bin/grpc_health_probe \
        "https://github.com/grpc-ecosystem/grpc-health-probe/releases/download/${GRPC_HEALTH_PROBE_VERSION}/grpc_health_probe-linux-amd64" \
    && chmod +x /usr/local/bin/grpc_health_probe

WORKDIR /app

# Install Python dependencies (PyTorch CUDA 12.1, SciPy, pycma, gRPC)
COPY requirements.txt /app/requirements.txt
RUN python3.11 -m pip install --no-cache-dir -r /app/requirements.txt

# Copy math-core and gRPC layer source code
COPY src/ /app/src/

EXPOSE 50051

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=3 \
    CMD ["/usr/local/bin/grpc_health_probe", "-addr=127.0.0.1:50051"]

CMD ["python3.11", "-m", "src.grpc_layer.math_server"]
