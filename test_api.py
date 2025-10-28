#!/usr/bin/env python3
"""
Exemplo de como usar a API do Mobilize BodyModel para gerar reconstruções 3D
"""

import requests
import os
from pathlib import Path

def test_reconstruction_endpoint():
    """Testar o endpoint de reconstrução 3D"""
    
    # URL da API (ajuste conforme necessário)
    api_url = "http://localhost:8000"
    
    # Caminho do vídeo de teste
    video_path = "testeUbiquos.mp4"  # Usar vídeo de teste disponível
    
    if not os.path.exists(video_path):
        # Tentar outros vídeos disponíveis
        for video_name in ["WIN_20250715_13_22_03_Pro.mp4", "testeUbiquos.mp4"]:
            if os.path.exists(video_name):
                video_path = video_name
                break
        else:
            print(f"Erro: Nenhum vídeo de teste encontrado!")
            print("Vídeos procurados: testeUbiquos.mp4, WIN_20250715_13_22_03_Pro.mp4")
            return
    
    print(f"Enviando vídeo: {video_path}")
    
    try:
        # Enviar vídeo para processamento
        with open(video_path, 'rb') as video_file:
            response = requests.post(
                f"{api_url}/reconstruct-video",
                files={'file': video_file},
                timeout=300  # 5 minutos timeout
            )
        
        if response.status_code == 200:
            # Salvar arquivo de reconstrução
            output_filename = f"{Path(video_path).stem}_reconstruction.mp4"
            with open(output_filename, 'wb') as output_file:
                output_file.write(response.content)
            
            print(f"✅ Reconstrução salva em: {output_filename}")
            
            # Mostrar informações do processamento
            headers = response.headers
            if 'X-Frames-Processed' in headers:
                print(f"📊 Frames processados: {headers['X-Frames-Processed']}")
            if 'X-Video-FPS' in headers:
                print(f"🎬 FPS: {headers['X-Video-FPS']}")
            
        else:
            print(f"❌ Erro HTTP {response.status_code}: {response.text}")
    
    except requests.exceptions.Timeout:
        print("❌ Timeout: Processamento demorou mais que o esperado")
    except requests.exceptions.ConnectionError:
        print("❌ Erro de conexão: Verifique se o servidor está rodando")
    except Exception as e:
        print(f"❌ Erro: {e}")

def test_health_check():
    """Testar se o serviço está funcionando"""
    try:
        response = requests.get("http://localhost:8000/health", timeout=10)
        if response.status_code == 200:
            print("✅ Serviço está funcionando!")
            print(f"Status: {response.json()}")
        else:
            print(f"❌ Serviço não está funcionando: {response.status_code}")
    except Exception as e:
        print(f"❌ Não foi possível conectar ao serviço: {e}")

def main():
    """Função principal"""
    print("=== Teste da API Mobilize BodyModel ===\n")
    
    # Verificar se o serviço está funcionando
    print("1. Verificando saúde do serviço...")
    test_health_check()
    print()
    
    # Testar reconstrução
    print("2. Testando endpoint de reconstrução...")
    test_reconstruction_endpoint()

if __name__ == "__main__":
    main()