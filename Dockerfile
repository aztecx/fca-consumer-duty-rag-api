FROM ollama/ollama:latest

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model during the build
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Download the language model during the build
RUN ollama serve & \
    until ollama list > /dev/null 2>&1; do sleep 1; done; \
    ollama pull qwen2.5:3b

COPY . /app

EXPOSE 8000

ENTRYPOINT []
CMD ["bash", "-c", "ollama serve & until ollama list > /dev/null 2>&1; do sleep 1; done; exec uvicorn main:app --host 0.0.0.0 --port 8000"]