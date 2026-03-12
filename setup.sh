#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

START_SERVICES=0
PULL_MODEL=0
PULL_EMBED_MODEL=0
EXPORT_REQUIREMENTS=0
WITH_OLLAMA_CONTAINER=0

for arg in "$@"; do
  case "$arg" in
    --start-services)
      START_SERVICES=1
      ;;
    --pull-model)
      PULL_MODEL=1
      ;;
    --pull-embed-model)
      PULL_EMBED_MODEL=1
      ;;
    --export-requirements)
      EXPORT_REQUIREMENTS=1
      ;;
    --with-ollama-container)
      WITH_OLLAMA_CONTAINER=1
      ;;
    *)
      echo "Unknown option: $arg"
      echo "Usage: ./setup.sh [--start-services] [--with-ollama-container] [--pull-model] [--pull-embed-model] [--export-requirements]"
      exit 1
      ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Install it from https://docs.astral.sh/uv/getting-started/installation/."
  exit 1
fi

echo "Syncing Python dependencies with uv..."
uv sync --dev

if [[ "$EXPORT_REQUIREMENTS" -eq 1 ]]; then
  echo "Exporting requirements.txt from uv lock..."
  uv export --format requirements-txt --no-hashes --output-file requirements.txt
fi

if [[ "$START_SERVICES" -eq 1 ]]; then
  if ! command -v docker >/dev/null 2>&1; then
    echo "Docker is not installed. Install Docker Desktop and retry."
    exit 1
  fi

  echo "Starting local Qdrant service..."
  docker compose up -d qdrant

  if [[ "$WITH_OLLAMA_CONTAINER" -eq 1 ]]; then
    echo "Starting optional Ollama container service..."
    docker compose --profile ollama up -d ollama
  else
    echo "Skipping Ollama container startup. Using host Ollama at ${OLLAMA_BASE_URL:-http://127.0.0.1:11434}."
  fi
fi

if [[ "$PULL_MODEL" -eq 1 ]]; then
  model_name="${OLLAMA_MODEL:-mistral}"
  echo "Requesting Ollama model pull for: ${model_name}"
  curl --fail --silent --show-error \
    http://localhost:11434/api/pull \
    -d "{\"name\":\"${model_name}\"}" >/dev/null
  echo "Model pull request sent for ${model_name}."
fi

if [[ "$PULL_EMBED_MODEL" -eq 1 ]]; then
  embed_model_name="${OLLAMA_EMBED_MODEL:-mxbai-embed-large}"
  echo "Requesting Ollama embedding model pull for: ${embed_model_name}"
  curl --fail --silent --show-error \
    http://localhost:11434/api/pull \
    -d "{\"name\":\"${embed_model_name}\"}" >/dev/null
  echo "Embedding model pull request sent for ${embed_model_name}."
fi

echo "Setup complete."
