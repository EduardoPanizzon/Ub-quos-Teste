#!/usr/bin/env python3
"""
Script de entrada para o serviço Mobilize BodyModel
Fornece múltiplas interfaces: API REST, CLI, e Gradio
"""

import os
import sys

# CONFIGURAR APENAS SUPRESSÕES BÁSICAS DE CUDA
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'  # Manter warnings importantes
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['MUJOCO_GL'] = 'osmesa'

import logging
import argparse
from pathlib import Path
import time
import warnings

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_environment():
    """Configurar ambiente e verificar dependências"""
    logger.info("Configurando ambiente...")
    
    # Verificar se os diretórios necessários existem
    Path("/app/data").mkdir(exist_ok=True)
    Path("/app/output").mkdir(exist_ok=True)
    Path("/app/cache").mkdir(exist_ok=True)
    
    try:
        # Importar TensorFlow 
        import tensorflow as tf
        tf.get_logger().setLevel('WARNING')  # Permitir warnings importantes
        
        # Importar JAX
        import jax
        import numpy as np
        
        # Configurar TensorFlow para não consumir toda a memória
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                logger.info(f"TensorFlow configurado para {len(gpus)} GPU(s)")
            except RuntimeError as e:
                logger.warning(f"Erro ao configurar GPU TensorFlow: {e}")
        else:
            logger.info("TensorFlow rodando em modo CPU")
            
        # Configurar limite de memória TensorFlow (CPU)
        tf.config.experimental.set_memory_growth_all_gpus_enabled = False
        tf.config.experimental.enable_op_determinism()
        
        logger.info(f"TensorFlow: {tf.__version__}")
        logger.info(f"JAX: {jax.__version__}")
        logger.info(f"JAX devices: {jax.devices()}")
        
        # Verificar se monocular_demos está disponível
        try:
            from monocular_demos.biomechanics_mjx.forward_kinematics import ForwardKinematics
            logger.info("monocular_demos carregado com sucesso")
        except Exception as mj_error:
            logger.error(f"ERRO ao carregar monocular_demos: {mj_error}")
            raise mj_error
        
    except ImportError as e:
        logger.error(f"Erro ao importar dependências: {e}")
        raise e
    except Exception as e:
        logger.error(f"Erro na configuração: {e}")
        raise e

def process_video_file(video_path: str, output_dir: str = "/app/output"):
    """Processar um único arquivo de vídeo e gerar reconstrução 3D"""
    logger.info(f"Processando vídeo: {video_path}")
    
    # Verificar memória disponível
    import psutil
    memory = psutil.virtual_memory()
    logger.info(f"Memória disponível: {memory.available / 1024**3:.1f}GB de {memory.total / 1024**3:.1f}GB")
    
    if memory.available < 2 * 1024**3:  # Menos de 2GB disponível
        logger.warning("Pouca memória disponível - usando configurações conservadoras")
        batch_size = 4
    else:
        batch_size = 8
    
    try:
        # Importações necessárias
        import cv2
        import numpy as np
        import tensorflow as tf
        from monocular_demos.utils import load_metrabs, video_reader
        from monocular_demos.biomechanics_mjx.forward_kinematics import ForwardKinematics
        from monocular_demos.biomechanics_mjx.monocular_trajectory import fit_model, get_model
        from monocular_demos.dataset import MonocularDataset, get_samsung_calibration
        from monocular_demos.biomechanics_mjx.visualize import render_trajectory
        import jax.numpy as jnp
        import jax
        
        # Verificar se o arquivo existe
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Arquivo não encontrado: {video_path}")
        
        # Carregar modelo MeTRAbs
        logger.info("Carregando modelo MeTRAbs...")
        model = load_metrabs()
        
        # Processar vídeo
        logger.info("Processando quadros do vídeo...")
        vid, n_frames = video_reader(video_path)
        
        # Detectar poses
        logger.info("Detectando poses 2D e 3D...")
        accumulated = None
        frame_count = 0
        
        for i, frame_batch in enumerate(vid):
            # Limitar tamanho do batch se necessário
            if frame_batch.shape[0] > batch_size:
                # Processar em sub-batches menores
                for j in range(0, frame_batch.shape[0], batch_size):
                    sub_batch = frame_batch[j:j+batch_size]
                    logger.info(f"Processando frames {frame_count} a {frame_count + sub_batch.shape[0]-1}")
                    
                    pred = model.detect_poses_batched(sub_batch, skeleton='bml_movi_87')
                    frame_count += sub_batch.shape[0]
                    
                    if accumulated is None:
                        accumulated = pred
                    else:
                        for key in accumulated.keys():
                            accumulated[key] = tf.concat([accumulated[key], pred[key]], axis=0)
                    
                    # Limpeza de memória
                    del pred, sub_batch
                    import gc
                    gc.collect()
            else:
                logger.info(f"Processando batch {i+1} com {frame_batch.shape[0]} frames")
                pred = model.detect_poses_batched(frame_batch, skeleton='bml_movi_87')
                frame_count += frame_batch.shape[0]
                
                if accumulated is None:
                    accumulated = pred
                else:
                    for key in accumulated.keys():
                        accumulated[key] = tf.concat([accumulated[key], pred[key]], axis=0)
                
                # Limpeza de memória
                del pred
                import gc
                gc.collect()
        
        logger.info(f"Total de frames processados: {frame_count}")
        
        # Extrair dados das poses
        poses2d = accumulated['poses2d'].numpy()
        poses3d = accumulated['poses3d'].numpy()
        confidences = accumulated['confidences'].numpy()
        
        # Filtrar pessoa principal (maior confiança média)
        if len(poses2d) > 0:
            mean_confidences = np.mean(confidences, axis=(1, 2))
            best_person_idx = np.argmax(mean_confidences)
            
            poses2d = poses2d[best_person_idx:best_person_idx+1]
            poses3d = poses3d[best_person_idx:best_person_idx+1]
            confidences = confidences[best_person_idx:best_person_idx+1]
        
        # Criar timestamps
        fps = 30  # Assumir 30 FPS
        n_frames = poses2d.shape[1] if len(poses2d) > 0 else 0
        timestamps = np.linspace(0, n_frames/fps, n_frames)
        
        logger.info(f"Processado {n_frames} frames, {len(poses2d)} pessoas detectadas")
        
        # Salvar dados extraídos
        data_path = Path(output_dir) / f"{Path(video_path).stem}_data.npz"
        np.savez(data_path, 
                poses2d=poses2d,
                poses3d=poses3d,
                confidences=confidences,
                timestamps=timestamps)
        
        # Configurar parâmetros da câmera (padrão Samsung)
        camera_params = get_samsung_calibration()
        
        # Criar dataset para treinamento
        logger.info("Criando dataset para otimização biomecânica...")
        dataset = MonocularDataset(
            timestamps=[timestamps],
            keypoints_2d=[poses2d[0]],
            keypoints_3d=[poses3d[0]], 
            keypoint_confidence=[confidences[0]],
            camera_params=camera_params,
            sample_length=64
        )
        
        # Inicializar modelo biomecânico
        logger.info("Inicializando modelo biomecânico...")
        try:
            fk = ForwardKinematics()
            model_wrapper = get_model(fk, key=jax.random.PRNGKey(0))
            
            # Treinar modelo (versão simplificada)
            logger.info("Otimizando modelo biomecânico...")
            trained_model = fit_model(
                model_wrapper,
                dataset,
                max_iters=100,  # Reduzido para ser mais rápido
                lr_init_value=1e-3,
                verbose=True
            )
            
            # Gerar trajetória otimizada
            logger.info("Gerando reconstrução 3D...")
            (states, _, _), (angles, velocities, _), _ = trained_model(timestamps)
            
            # Renderizar vídeo de reconstrução
            reconstruction_path = Path(output_dir) / f"{Path(video_path).stem}_reconstruction.mp4"
            
            # Usar visualização simples se render_trajectory não funcionar
            try:
                render_trajectory(
                    states,
                    timestamps,
                    str(reconstruction_path),
                    fps=fps
                )
                logger.info(f"Reconstrução salva em: {reconstruction_path}")
                
            except Exception as render_error:
                logger.warning(f"Erro na renderização avançada: {render_error}")
                # Fallback: criar visualização simples
                reconstruction_path = create_simple_reconstruction(
                    poses3d[0], timestamps, str(reconstruction_path), fps
                )
            
        except Exception as bio_error:
            logger.warning(f"Erro no modelo biomecânico: {bio_error}")
            # Fallback: usar poses 3D diretamente
            reconstruction_path = Path(output_dir) / f"{Path(video_path).stem}_reconstruction.mp4"
            reconstruction_path = create_simple_reconstruction(
                poses3d[0], timestamps, str(reconstruction_path), fps
            )
        
        return {
            'data_file': str(data_path),
            'reconstruction_file': str(reconstruction_path),
            'n_frames': n_frames,
            'fps': fps
        }
        
    except Exception as e:
        logger.error(f"Erro ao processar vídeo: {e}")
        raise

def create_simple_reconstruction(poses3d, timestamps, output_path, fps=30):
    """Criar uma reconstrução simples usando matplotlib"""
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import numpy as np
    from mpl_toolkits.mplot3d import Axes3D
    
    logger.info("Criando reconstrução simples com matplotlib...")
    
    # Configurar figura 3D
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Definir conexões esqueléticas básicas (simplificado)
    skeleton_connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Coluna vertebral
        (1, 5), (5, 6), (6, 7),          # Braço direito  
        (1, 8), (8, 9), (9, 10),         # Braço esquerdo
        (0, 11), (11, 12), (12, 13),     # Perna direita
        (0, 14), (14, 15), (15, 16)      # Perna esquerda
    ]
    
    def animate(frame):
        ax.clear()
        
        if frame < len(poses3d):
            pose = poses3d[frame]
            
            # Plotar pontos
            ax.scatter(pose[:, 0], pose[:, 1], pose[:, 2], c='red', s=50)
            
            # Plotar conexões
            for connection in skeleton_connections:
                if connection[0] < len(pose) and connection[1] < len(pose):
                    start, end = connection
                    ax.plot([pose[start, 0], pose[end, 0]],
                           [pose[start, 1], pose[end, 1]], 
                           [pose[start, 2], pose[end, 2]], 'b-', linewidth=2)
        
        # Configurar visualização
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.set_title(f'Reconstrução 3D - Frame {frame}')
        
        # Manter escala consistente
        if len(poses3d) > 0:
            all_points = poses3d.reshape(-1, 3)
            ax.set_xlim([np.min(all_points[:, 0]), np.max(all_points[:, 0])])
            ax.set_ylim([np.min(all_points[:, 1]), np.max(all_points[:, 1])])
            ax.set_zlim([np.min(all_points[:, 2]), np.max(all_points[:, 2])])
    
    # Criar animação
    anim = animation.FuncAnimation(
        fig, animate, frames=len(poses3d), 
        interval=1000/fps, repeat=True
    )
    
    # Salvar como MP4
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata=dict(artist='Mobilize'), bitrate=1800)
    anim.save(output_path, writer=writer)
    
    plt.close()
    logger.info(f"Reconstrução simples salva em: {output_path}")
    return output_path

def run_api_server():
    """Executar servidor API usando FastAPI"""
    try:
        from fastapi import FastAPI, UploadFile, File, HTTPException
        from fastapi.responses import JSONResponse, FileResponse
        import uvicorn
        import shutil
        
        app = FastAPI(title="Mobilize BodyModel API", version="1.0.0")
        
        @app.get("/health")
        async def health_check():
            return {"status": "healthy", "service": "mobilize-bodymodel"}
        
        @app.post("/process-video")
        async def process_video(file: UploadFile = File(...)):
            """Endpoint para processar vídeo e retornar dados (poses, keypoints)"""
            try:
                # Salvar arquivo temporário
                temp_path = f"/tmp/{file.filename}"
                with open(temp_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                
                # Processar vídeo
                result = process_video_file(temp_path)
                
                # Retornar arquivo de dados
                return FileResponse(
                    result['data_file'],
                    media_type='application/octet-stream',
                    filename=f"{Path(file.filename).stem}_data.npz"
                )
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.post("/reconstruct-video")
        async def reconstruct_video(file: UploadFile = File(...)):
            """Endpoint para processar vídeo e retornar reconstrução 3D em MP4"""
            try:
                # Validar tipo de arquivo
                if not file.filename.lower().endswith(('.mp4', '.mov', '.avi')):
                    raise HTTPException(
                        status_code=400, 
                        detail="Formato de arquivo não suportado. Use MP4, MOV ou AVI."
                    )
                
                # Salvar arquivo temporário
                temp_path = f"/tmp/{file.filename}"
                with open(temp_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                
                # Processar vídeo e gerar reconstrução
                logger.info(f"Iniciando processamento de reconstrução para: {file.filename}")
                result = process_video_file(temp_path)
                
                # Verificar se o arquivo de reconstrução foi gerado
                if not os.path.exists(result['reconstruction_file']):
                    raise HTTPException(
                        status_code=500, 
                        detail="Falha ao gerar arquivo de reconstrução"
                    )
                
                # Retornar arquivo de reconstrução MP4
                return FileResponse(
                    result['reconstruction_file'],
                    media_type='video/mp4',
                    filename=f"{Path(file.filename).stem}_reconstruction.mp4",
                    headers={
                        "X-Frames-Processed": str(result['n_frames']),
                        "X-Video-FPS": str(result['fps'])
                    }
                )
                
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Erro no endpoint reconstruct-video: {e}")
                raise HTTPException(status_code=500, detail=f"Erro interno: {str(e)}")
        
        @app.get("/")
        async def root():
            return {
                "message": "Mobilize BodyModel Service",
                "endpoints": {
                    "/health": "Health check",
                    "/process-video": "Extract poses and keypoints (returns .npz)",
                    "/reconstruct-video": "Generate 3D reconstruction (returns .mp4)"
                },
                "version": "1.0.0",
                "supported_formats": ["mp4", "mov", "avi"]
            }
        
        logger.info("Iniciando servidor API na porta 8000...")
        uvicorn.run(app, host="0.0.0.0", port=8000)
        
    except ImportError:
        logger.error("FastAPI não disponível. Instale com: pip install fastapi uvicorn")
        sys.exit(1)

def run_gradio_interface():
    """Executar interface Gradio"""
    try:
        import gradio as gr
        
        def process_uploaded_video(video_file):
            """Processar vídeo enviado via Gradio"""
            if video_file is None:
                return "Nenhum vídeo enviado"
            
            try:
                result_path = process_video_file(video_file.name)
                return f"Processamento concluído! Resultado salvo em: {result_path}"
            except Exception as e:
                return f"Erro: {str(e)}"
        
        # Criar interface
        interface = gr.Interface(
            fn=process_uploaded_video,
            inputs=gr.Video(label="Envie seu vídeo"),
            outputs=gr.Textbox(label="Resultado"),
            title="Mobilize BodyModel - Análise Biomecânica",
            description="Envie um vídeo para análise de movimento e pose 3D"
        )
        
        logger.info("Iniciando interface Gradio na porta 8000...")
        interface.launch(server_name="0.0.0.0", server_port=8000)
        
    except ImportError:
        logger.error("Gradio não disponível. Instale com: pip install gradio")
        sys.exit(1)

def run_batch_processing():
    """Executar processamento em lote de vídeos"""
    import shutil
    
    data_dir = Path("/app/data")
    output_dir = Path("/app/output")
    processed_dir = data_dir / "processed"
    failed_dir = data_dir / "failed"
    
    # Criar diretórios necessários
    processed_dir.mkdir(exist_ok=True)
    failed_dir.mkdir(exist_ok=True)
    
    logger.info(f"Iniciando processamento em lote no diretório: {data_dir}")
    
    # Processar apenas uma vez, não em loop infinito
    try:
        # Procurar vídeos para processar
        video_files = list(data_dir.glob("*.mp4")) + list(data_dir.glob("*.mov")) + list(data_dir.glob("*.avi"))
        
        if not video_files:
            logger.info("Nenhum vídeo encontrado para processar")
            return
        
        logger.info(f"Encontrados {len(video_files)} vídeos para processar")
        
        for video_file in video_files:
            result_file = output_dir / f"{video_file.stem}_reconstruction.mp4"
            data_file = output_dir / f"{video_file.stem}_data.npz"
            
            # Verificar se já foi processado (ambos os arquivos de saída)
            if result_file.exists() and data_file.exists():
                logger.info(f"Arquivo {video_file.name} já foi processado, movendo para pasta processed")
                shutil.move(str(video_file), str(processed_dir / video_file.name))
                continue
            
            logger.info(f"Processando {video_file.name}...")
            try:
                result = process_video_file(str(video_file), str(output_dir))
                logger.info(f"✅ Processamento concluído: {video_file.name}")
                
                # Mover arquivo processado com sucesso
                shutil.move(str(video_file), str(processed_dir / video_file.name))
                
            except Exception as e:
                logger.error(f"❌ Erro ao processar {video_file.name}: {e}")
                # Mover arquivo que falhou para pasta failed
                shutil.move(str(video_file), str(failed_dir / video_file.name))
        
        logger.info("🎉 Processamento em lote concluído!")
        
    except Exception as e:
        logger.error(f"Erro no processamento em lote: {e}")
        raise

def main():
    """Função principal"""
    parser = argparse.ArgumentParser(description="Mobilize BodyModel Service")
    parser.add_argument("--mode", choices=["api", "gradio", "batch", "cli"], 
                       default="api", help="Modo de execução")
    parser.add_argument("--video", help="Caminho do vídeo para processar (modo CLI)")
    parser.add_argument("--output", default="/app/output", help="Diretório de saída")
    
    args = parser.parse_args()
    
    # Configurar ambiente
    setup_environment()
    
    logger.info(f"Iniciando serviço no modo: {args.mode}")
    
    if args.mode == "api":
        run_api_server()
    elif args.mode == "gradio":
        run_gradio_interface()
    elif args.mode == "batch":
        run_batch_processing()
    elif args.mode == "cli":
        if not args.video:
            logger.error("Especifique o caminho do vídeo com --video")
            sys.exit(1)
        
        result = process_video_file(args.video, args.output)
        logger.info(f"Processamento concluído: {result}")
    
    else:
        logger.error(f"Modo desconhecido: {args.mode}")
        sys.exit(1)

if __name__ == "__main__":
    main()