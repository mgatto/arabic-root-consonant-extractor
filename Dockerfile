# Use micromamba base image with CUDA 12.4.1 support
FROM mambaorg/micromamba:cuda12.4.1-ubuntu22.04

# Metadata labels
LABEL maintainer="Arabic Root Prediction Model"
LABEL description="Docker image for training and evaluating Arabic triliteral root prediction model using bidirectional LSTM"
LABEL version="1.0"
LABEL org.opencontainers.image.title="Arabic Root Prediction Model"
LABEL org.opencontainers.image.description="Character-level bidirectional LSTM model for predicting Arabic triliteral roots from words"
LABEL org.opencontainers.image.version="1.0"

# Install system dependencies
USER root
RUN apt-get update && apt-get install -y \
    libicu-dev \
    locales \
    && locale-gen ar_AE.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

# Switch to micromamba user
USER $MAMBA_USER

# Set environment variables
ENV LANG=ar_AE.UTF-8
ENV PYTHONUNBUFFERED=1
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app

# Copy dependency files first (changes infrequently, enables better layer caching)
COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml .
RUN micromamba env create -f environment.yml && \
    micromamba clean -afy

# Install PyTorch with CUDA 12.4 support via pip (after environment creation)
# PyTorch 2.8.0 with CUDA 12.4 support
RUN micromamba run -n roots-predictor pip install --no-cache-dir \
    torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu124

# Copy data directory (changes infrequently, but large - consider volume mount for production)
COPY --chown=$MAMBA_USER:$MAMBA_USER data/ /app/data/

# Copy documentation (changes infrequently)
COPY --chown=$MAMBA_USER:$MAMBA_USER README.mkd /app/

# Copy source code last (changes most frequently - this layer will be rebuilt often)
COPY --chown=$MAMBA_USER:$MAMBA_USER *.py /app/

# Create models and results directories for saving/loading trained models and plots
RUN mkdir -p /app/models /app/results

# Default command - use micromamba to run Python in the environment
# Default to showing help information
ENTRYPOINT ["micromamba", "run", "-n", "roots-predictor", "python", "main.py"]
CMD ["--info"]
#CMD ["micromamba", "run", "-n", "roots-predictor", "python", "main.py", "--info"]