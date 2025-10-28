# Mobilize BodyModel - Docker Service

Este projeto containeriza o sistema de análise biomecânica Mobilize BodyModel para facilitar deploy e uso em diferentes ambientes.

## 🚀 Quick Start

### Pré-requisitos
- Docker >= 20.10
- Docker Compose >= 2.0
- 8GB+ RAM recomendado
- GPU NVIDIA (opcional, para aceleração)

### Instalação Rápida

```bash
# 1. Clone/copie os arquivos do projeto
git clone <seu-repositorio>
cd tentativa2

# 2. Construir e iniciar o serviço
docker-compose up --build

# 3. Acesse a interface
# API: http://localhost:8000
# Gradio: http://localhost:8000 (se configurado)
```

## 📁 Estrutura do Projeto

```
tentativa2/
├── Dockerfile                 # Configuração do container
├── docker-compose.yml        # Orquestração de serviços
├── entrypoint.py             # Script principal do serviço
├── requirements.txt          # Dependências Python (auto-gerado)
├── .dockerignore             # Arquivos excluídos do build
├── data/                     # Vídeos para processamento
├── output/                   # Resultados gerados
└── cache/                    # Cache do JAX
```

## 🎯 Modos de Execução

### 1. API REST (Padrão)
```bash
docker-compose up
```
**Endpoints disponíveis:**
- `POST /reconstruct-video` - **🎯 NOVO**: Gerar reconstrução 3D (retorna .mp4)
- `POST /process-video` - Extrair poses e keypoints (retorna .npz)
- `GET /health` - Health check
- `GET /` - Documentação da API

**Formatos suportados:** MP4, MOV, AVI

### 2. Interface Gradio
```bash
docker-compose run mobilize-biomechanics python entrypoint.py --mode gradio
```

### 3. Processamento em Lote
```bash
# Coloque vídeos na pasta ./data/
docker-compose run mobilize-biomechanics python entrypoint.py --mode batch
```

### 4. CLI - Processamento Individual
```bash
docker-compose run mobilize-biomechanics python entrypoint.py --mode cli --video /app/data/video.mp4
```

## 🔧 Configuração

### Variáveis de Ambiente

| Variável | Descrição | Padrão |
|----------|-----------|---------|
| `MUJOCO_GL` | Modo de renderização MuJoCo | `osmesa` |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | Pré-alocação de memória JAX | `false` |
| `JAX_CACHE_DIR` | Diretório de cache JAX | `/app/cache` |

### Configuração GPU (NVIDIA)

Para usar GPU, descomente as linhas no `docker-compose.yml`:

```yaml
# runtime: nvidia
# environment:
#   - NVIDIA_VISIBLE_DEVICES=all
#   - NVIDIA_DRIVER_CAPABILITIES=compute,utility
```

E instale o [NVIDIA Container Runtime](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

### Volumes Persistentes

```yaml
volumes:
  - ./data:/app/data          # Vídeos de entrada
  - ./output:/app/output      # Resultados
  - ./cache:/app/cache        # Cache para performance
```

## 📊 Uso da API

### Novo Endpoint: Reconstrução 3D

#### Processar e Gerar Reconstrução MP4

```bash
curl -X POST "http://localhost:8000/reconstruct-video" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@caminho/para/video.mp4" \
     -o reconstruction.mp4
```

#### Processar e Extrair Dados (Poses/Keypoints)

```bash
curl -X POST "http://localhost:8000/process-video" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@caminho/para/video.mp4" \
     -o dados.npz
```

### Python
```python
import requests

# Gerar reconstrução 3D
with open('video.mp4', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/reconstruct-video',
        files={'file': f}
    )

# Salvar vídeo de reconstrução
with open('reconstruction.mp4', 'wb') as f:
    f.write(response.content)

print(f"Frames processados: {response.headers.get('X-Frames-Processed')}")
print(f"FPS: {response.headers.get('X-Video-FPS')}")
```

### Teste Rápido
```bash
# Usar script de teste incluído
python test_api.py
```

## 🛠️ Desenvolvimento

### Build Local
```bash
docker build -t mobilize-bodymodel .
```

### Debug/Desenvolvimento
```bash
# Rodar container interativo
docker run -it --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/output:/app/output \
  mobilize-bodymodel bash
```

### Logs
```bash
# Ver logs do serviço
docker-compose logs -f mobilize-biomechanics

# Logs específicos
docker logs mobilize_service
```

## 📋 Dependências Principais

- **TensorFlow 2.16.0** - Modelos de visão computacional
- **JAX 0.4.25** - Computação científica acelerada
- **MuJoCo 3.1.0** - Simulação física
- **OpenCV** - Processamento de vídeo
- **monocular-demos** - Análise biomecânica
- **GaitTransformer** - Análise de marcha

## 🚨 Troubleshooting

### Problemas Comuns

1. **Erro de memória**
   ```bash
   # Aumentar limite no docker-compose.yml
   deploy:
     resources:
       limits:
         memory: 16G
   ```

2. **MuJoCo não renderiza**
   ```bash
   # Verificar se MUJOCO_GL está configurado
   export MUJOCO_GL=osmesa
   ```

3. **Cache JAX**
   ```bash
   # Limpar cache se houver problemas
   docker-compose down
   sudo rm -rf ./cache/*
   docker-compose up --build
   ```

### Performance

- **CPU**: Mínimo 4 cores, recomendado 8+
- **RAM**: Mínimo 8GB, recomendado 16GB+
- **GPU**: NVIDIA com CUDA 11.8+ (opcional)
- **Storage**: 10GB+ livres para cache e modelos

## 📈 Monitoramento

### Health Check
```bash
curl http://localhost:8000/health
```

### Métricas de Sistema
```bash
# CPU e memória do container
docker stats mobilize_service

# Logs em tempo real
docker-compose logs -f
```

## 🔒 Segurança

- Configurar firewall para portas expostas
- Usar volumes read-only quando possível
- Considerar autenticação para APIs em produção
- Manter dependências atualizadas

## 📞 Suporte

- **Issues**: Reporte problemas no repositório
- **Documentação**: Consulte notebooks originais
- **Performance**: Ajuste recursos no docker-compose.yml

---

## 📄 Licença

Este projeto segue a mesma licença do monocular-demos original.

## 🤝 Contribuições

Contribuições são bem-vindas! Por favor:

1. Fork o projeto
2. Crie uma branch para sua feature
3. Commit suas mudanças
4. Abra um Pull Request