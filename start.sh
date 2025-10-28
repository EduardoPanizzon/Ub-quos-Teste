#!/bin/bash
# Script wrapper para suprimir warnings CUDA completamente

# Configurar variáveis de ambiente para supressão máxima
export PYTHONWARNINGS=ignore
export TF_CPP_MIN_LOG_LEVEL=3
export TF_ENABLE_ONEDNN_OPTS=0
export CUDA_VISIBLE_DEVICES=""
export JAX_PLATFORMS=cpu
export JAX_MEMORY_PREALLOCATION=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=osmesa
export GRPC_VERBOSITY=ERROR
export GLOG_minloglevel=3
export TF_FORCE_GPU_ALLOW_GROWTH=true

# Executar Python com supressão de stderr para warnings CUDA
exec python entrypoint.py "$@" 2> >(grep -v -E "(Unable to register|CUDA error|cuda_|cuDNN|cuBLAS|cuFFT)" >&2)