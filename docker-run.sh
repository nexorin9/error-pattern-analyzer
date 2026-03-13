#!/bin/bash
# Docker run script for Error Pattern Analyzer

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== Error Pattern Analyzer Docker Runner ===${NC}"

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo -e "${RED}Error: Docker is not installed. Please install Docker first.${NC}"
    exit 1
fi

# Check if Docker daemon is running
if ! docker info &> /dev/null; then
    echo -e ${YELLOW}Warning: Docker daemon may not be running${NC}
fi

# Parse command line arguments
COMMAND="${1:-run}"

case "$COMMAND" in
    build)
        echo -e "${GREEN}Building Docker image...${NC}"
        docker build -t error-pattern-analyzer .
        echo -e "${GREEN}Build complete!${NC}"
        ;;

    run)
        echo -e "${GREEN}Starting Error Pattern Analyzer...${NC}"
        # Check if container exists
        if [ "$(docker ps -q -f name=error-pattern-analyzer)" ]; then
            echo -e "${YELLOW}Container already running. Use 'docker logs error-pattern-analyzer' to view logs.${NC}"
            docker ps -a --filter name=error-pattern-analyzer
        else
            # Check if image exists
            if [ ! "$(docker images -q error-pattern-analyzer)" ]; then
                echo -e "${YELLOW}Image not found. Building...${NC}"
                docker build -t error-pattern-analyzer .
            fi
            docker run -d \
                --name error-pattern-analyzer \
                -p 5000:5000 \
                -v $(pwd)/data:/app/data \
                -v $(pwd)/logs:/app/logs \
                -e PYTHONUNBUFFERED=1 \
                error-pattern-analyzer
            echo -e "${GREEN}Container started!${NC}"
        fi
        ;;

    stop)
        echo -e "${YELLOW}Stopping container...${NC}"
        docker stop error-pattern-analyzer 2>/dev/null || true
        docker rm error-pattern-analyzer 2>/dev/null || true
        echo -e "${GREEN}Container stopped and removed.${NC}"
        ;;

    logs)
        docker logs -f error-pattern-analyzer
        ;;

    status)
        echo -e "${GREEN}=== Container Status ===${NC}"
        docker ps -a --filter name=error-pattern-analyzer
        echo ""
        echo -e "${GREEN}=== Health Check ===${NC}"
        docker inspect --format='{{.State.Health.Status}}' error-pattern-analyzer 2>/dev/null || echo "Container not found"
        ;;

    *)
        echo -e "${YELLOW}Usage: $0 {build|run|stop|logs|status}${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}=== Available Commands ===${NC}"
echo "  docker-compose up -d              # Start with docker-compose"
echo "  docker-compose down               # Stop and remove containers"
echo "  docker-compose logs -f            # View logs"
echo ""
echo -e "${YELLOW}Web interface will be available at http://localhost:5000${NC}"
