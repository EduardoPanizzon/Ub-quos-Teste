#!/bin/bash
# Script para facilitar o uso do Docker Mobilize BodyModel

set -e

show_help() {
    echo "Uso: ./run.sh [COMANDO]"
    echo ""
    echo "Comandos disponíveis:"
    echo "  build      - Construir imagem Docker"
    echo "  start      - Iniciar serviço (API)"
    echo "  stop       - Parar serviço"
    echo "  logs       - Ver logs do serviço"
    echo "  shell      - Entrar no container (debug)"
    echo "  test       - Testar API"
    echo "  gradio     - Iniciar interface Gradio"
    echo "  batch      - Processamento em lote"
    echo "  clean      - Limpar containers e volumes"
    echo ""
    echo "Exemplos:"
    echo "  ./run.sh build && ./run.sh start"
    echo "  ./run.sh test"
    echo "  ./run.sh logs -f"
}

case "$1" in
    build)
        echo "🏗️ Construindo imagem Docker..."
        docker-compose build
        echo "✅ Build concluído!"
        ;;
    
    start)
        echo "🚀 Iniciando serviço..."
        docker-compose up -d
        echo "✅ Serviço iniciado em http://localhost:8000"
        echo "Para ver logs: ./run.sh logs"
        ;;
    
    stop)
        echo "🛑 Parando serviço..."
        docker-compose down
        echo "✅ Serviço parado!"
        ;;
    
    logs)
        shift
        docker-compose logs "$@" mobilize-biomechanics
        ;;
    
    shell)
        echo "🐚 Entrando no container..."
        docker-compose exec mobilize-biomechanics bash
        ;;
    
    test)
        echo "🧪 Testando API..."
        python3 test_api.py
        ;;
    
    gradio)
        echo "🎨 Iniciando interface Gradio..."
        docker-compose run --rm -p 8000:8000 mobilize-biomechanics python entrypoint.py --mode gradio
        ;;
    
    batch)
        echo "📦 Iniciando processamento em lote..."
        echo "Coloque vídeos na pasta ./data/"
        docker-compose run --rm mobilize-biomechanics python entrypoint.py --mode batch
        ;;
    
    clean)
        echo "🧹 Limpando containers e volumes..."
        docker-compose down -v
        docker system prune -f
        echo "✅ Limpeza concluída!"
        ;;
    
    *)
        show_help
        ;;
esac