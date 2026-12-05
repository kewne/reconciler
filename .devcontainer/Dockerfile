FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

# Install system dependencies: Tesseract OCR (English + Portuguese) and tools for Ollama
RUN rm -f /etc/apt/sources.list.d/yarn.list \
    && apt-get update && export DEBIAN_FRONTEND=noninteractive \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        tesseract-ocr-por \
        curl \
        ca-certificates \
        zstd \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama CLI
RUN curl -fsSL https://ollama.com/install.sh | sh

# Pre-create Ollama data directory with vscode ownership so named volumes inherit it
RUN mkdir -p /home/vscode/.ollama && chown -R vscode:vscode /home/vscode/.ollama
