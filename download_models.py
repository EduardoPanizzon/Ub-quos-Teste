#!/usr/bin/env python3
"""
Script para pré-baixar modelos durante o build do Docker
"""

import os
import sys
import logging
import warnings

# Suprimir warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def download_metrabs_model():
    """Baixar o modelo MeTRAbs"""
    try:
        logger.info("Iniciando download do modelo MeTRAbs...")
        
        # Importar bibliotecas necessárias
        import tensorflow_hub as tfhub
        import tensorflow as tf
        
        # Configurar TensorFlow para modo silencioso
        tf.get_logger().setLevel('ERROR')
        
        # URL do modelo MeTRAbs
        model_url = "https://bit.ly/metrabs_l"
        
        # Baixar o modelo (será armazenado em cache)
        logger.info(f"Baixando modelo de: {model_url}")
        model = tfhub.load(model_url)
        
        logger.info("✅ Modelo MeTRAbs baixado com sucesso!")
        
        # Verificar se o modelo foi carregado
        if hasattr(model, 'signatures'):
            logger.info(f"Modelo carregado com {len(model.signatures)} assinaturas")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Erro ao baixar modelo MeTRAbs: {e}")
        return False

def download_models():
    """Função principal para baixar todos os modelos"""
    logger.info("=== Pré-download de Modelos ===")
    
    success = True
    
    # Baixar MeTRAbs
    if not download_metrabs_model():
        success = False
    
    if success:
        logger.info("✅ Todos os modelos foram baixados com sucesso!")
    else:
        logger.error("❌ Alguns modelos falharam no download")
        
    return success

if __name__ == "__main__":
    success = download_models()
    sys.exit(0 if success else 1)