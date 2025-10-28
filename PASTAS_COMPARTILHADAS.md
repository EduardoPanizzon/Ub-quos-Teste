# Pastas Compartilhadas do Container

Este projeto está configurado com pastas compartilhadas entre o seu sistema Windows e o container Docker.

## Estrutura das Pastas

### 📁 `data/`
**Propósito**: Pasta para colocar vídeos que serão processados automaticamente
- **Local**: `./data` (na pasta do projeto)
- **Container**: `/app/data`
- **Uso**: Coloque seus vídeos (.mp4, .mov, .avi) aqui para processamento em lote

### 📁 `output/`
**Propósito**: Pasta onde os resultados processados são salvos
- **Local**: `./output` (na pasta do projeto)
- **Container**: `/app/output`
- **Conteúdo**: 
  - Vídeos de reconstrução 3D (`*_reconstruction.mp4`)
  - Dados de poses (`*_data.npz`)

### 📁 `videos/`
**Propósito**: Pasta adicional para organizar vídeos
- **Local**: `./videos` (na pasta do projeto)
- **Container**: `/app/videos`
- **Uso**: Pasta alternativa para organizar seus vídeos

### 📁 `cache/`
**Propósito**: Cache do sistema (JAX, modelos)
- **Local**: `./cache` (na pasta do projeto)
- **Container**: `/app/cache`
- **Uso**: Acelera carregamento de modelos entre execuções

## Como Usar

### 1. Colocar Vídeos para Processamento
```bash
# Copie seu vídeo para a pasta data
copy "C:\caminho\do\seu\video.mp4" ".\data\"
```

### 2. Processar via API
```bash
# Subir o container
docker-compose up -d

# Enviar vídeo via API
curl -X POST -F "file=@./data/seu_video.mp4" http://localhost:8000/reconstruct-video --output reconstrucao.mp4
```

### 3. Ver Resultados
Os arquivos processados aparecerão automaticamente na pasta `output/` do seu Windows.

## Estrutura de Arquivos

```
tentativa2/
├── data/               ← Seus vídeos de entrada
│   ├── video1.mp4
│   └── video2.mov
├── output/             ← Resultados processados
│   ├── video1_reconstruction.mp4
│   ├── video1_data.npz
│   ├── video2_reconstruction.mp4
│   └── video2_data.npz
├── videos/             ← Organização adicional
├── cache/              ← Cache do sistema
└── docker-compose.yml
```

## Endpoints da API

- **GET** `http://localhost:8000/` - Informações da API
- **GET** `http://localhost:8000/health` - Status do serviço
- **POST** `http://localhost:8000/reconstruct-video` - Processar vídeo e retornar reconstrução 3D
- **POST** `http://localhost:8000/process-video` - Extrair poses e retornar dados

## Formatos Suportados

- **Entrada**: MP4, MOV, AVI
- **Saída**: MP4 (reconstrução), NPZ (dados)