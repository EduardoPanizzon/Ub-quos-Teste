# Usar uma imagem base com Python e CUDA (opcional para GPU)
FROM python:3.12-slim

# Configurar variáveis de ambiente
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive
ENV MUJOCO_GL=osmesa
ENV TF_CPP_MIN_LOG_LEVEL=1
ENV CUDA_VISIBLE_DEVICES=""
ENV JAX_PLATFORMS=cpu

# Instalar dependências do sistema
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    build-essential \
    cmake \
    pkg-config \
    libgl1-mesa-dev \
    libgles2-mesa-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libglu1-mesa \
    libosmesa6-dev \
    libglfw3-dev \
    patchelf \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Criar diretório de trabalho
WORKDIR /app

# Copiar arquivos de dependências primeiro (para cache do Docker)
COPY requirements.txt .

# Criar arquivo requirements.txt se não existir
RUN if [ ! -f requirements.txt ]; then \
    echo "tensorflow==2.18.0" > requirements.txt && \
    echo "tensorflow-hub==0.16.1" >> requirements.txt && \
    echo "jax==0.4.34" >> requirements.txt && \
    echo "jaxlib==0.4.34" >> requirements.txt && \
    echo "mujoco==3.1.6" >> requirements.txt && \
    echo "mujoco-mjx==3.1.6" >> requirements.txt && \
    echo "opencv-python-headless==4.9.0.80" >> requirements.txt && \
    echo "matplotlib==3.8.3" >> requirements.txt && \
    echo "numpy==1.26.4" >> requirements.txt && \
    echo "plotly==5.17.0" >> requirements.txt && \
    echo "gradio==4.44.0" >> requirements.txt && \
    echo "tqdm==4.66.2" >> requirements.txt && \
    echo "equinox==0.11.7" >> requirements.txt && \
    echo "optax==0.2.3" >> requirements.txt && \
    echo "jaxtyping==0.2.34" >> requirements.txt && \
    echo "fastapi==0.115.0" >> requirements.txt && \
    echo "uvicorn==0.30.6" >> requirements.txt && \
    echo "python-multipart==0.0.12" >> requirements.txt && \
    echo "git+https://github.com/peabody124/GaitTransformer" >> requirements.txt; \
    fi

# Instalar dependências Python
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Clonar e instalar monocular-demos
RUN git clone https://github.com/IntelligentSensingAndRehabilitation/monocular-demos.git && \
    cd monocular-demos && \
    pip install --no-cache-dir .

# Copiar script de download de modelos
COPY download_models.py /app/download_models.py

# Pré-baixar modelos durante o build
RUN python /app/download_models.py

# Copiar código da aplicação
COPY . .

# Criar diretórios necessários
RUN mkdir -p /app/data /app/output /app/cache

# Configurar cache do JAX
ENV JAX_CACHE_DIR=/app/cache
RUN mkdir -p $JAX_CACHE_DIR

# Expor porta para serviços web (se necessário)
EXPOSE 8000

# Script de entrada
COPY entrypoint.py /app/entrypoint.py
RUN chmod +x /app/entrypoint.py

# Comando padrão
CMD ["python", "/app/entrypoint.py", "--mode", "api"]