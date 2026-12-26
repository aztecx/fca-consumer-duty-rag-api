# UK FCA Consumer Duty RAG API

A local question answering API for the FCA Consumer Duty guidance (FG22/5).
You send a question. The API finds the most relevant parts of the PDF and a local language model writes an answer using only those parts.

Everything runs inside one Docker container on your own machine. The container includes the code, Ollama, and the language model. No API keys, no paid services, and nothing to install except Docker.

## How it works

1. The FG22/5 PDF is split into chunks of 600 characters with 100 characters of overlap.
2. Each chunk is converted into an embedding with `all-MiniLM-L6-v2`.
3. The embeddings are stored in a FAISS index (the `vector_db` folder).
4. When a question arrives, the API retrieves the 3 most similar chunks.
5. The chunks and the question are sent to `qwen2.5:3b` running in Ollama.
6. The model answers using only those chunks. If the answer is not in them, it says so.

## Tech stack

- Python
- FastAPI and Uvicorn
- LangChain (LCEL)
- FAISS
- Hugging Face sentence-transformers (`all-MiniLM-L6-v2`)
- Ollama with `qwen2.5:3b`
- Docker Compose

## Project structure

```
my_rag_project/
  dataset/            The FG22/5 PDF
  vector_db/          Prebuilt FAISS index
  main.py             FastAPI app
  store_vector.py     Builds the FAISS index from the PDF
  query_rag.py        Runs one question from the command line
  ingest.py           Tests PDF loading and chunking
  requirements.txt    Python dependencies
  Dockerfile          Builds one image with the API, Ollama and the model
  docker-compose.yml  Runs the container
```

## Requirements

- Docker Desktop, installed and running
- Git
- Internet access for the first build only
- At least 10 GB of free disk space

## Quick start

### 1. Clone the repository

```
git clone aztecx/fca-consumer-duty-rag-api
cd my_rag_project
```

### 2. Build and start

```
docker compose up --build
```

The first build is slow (about 10 to 20 minutes) because it downloads the Python packages, the embedding model, and the language model into the image. After the build, nothing else is downloaded.

Wait until the logs show:

```
Uvicorn running on http://0.0.0.0:8000
```

### 3. Ask a question

Open http://localhost:8000/docs in your browser, open `POST /ask`, click "Try it out", and send:

```
{
  "question": "What are the requirements for firms regarding consumer understanding under the Consumer Duty?"
}
```

The response looks like this:

```
{
  "question": "What are the requirements for firms regarding consumer understanding under the Consumer Duty?",
  "answer": "According to the provided context, firms are required to ensure that their communications enable consumers to understand their products and services, their features and risks, and the implications of any decisions they must make. ..."
}
```

The first answer can take a minute because the model runs on CPU.

### 4. Try a question that is not in the document

```
{
  "question": "What is the capital of France?"
}
```

The API answers that the document does not contain this information. The model is instructed to answer only from the retrieved text.

## API endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| GET | `/` | Health check |
| POST | `/ask` | Ask a question about the guidance |

## Stop and clean up

Stop the container:

```
docker compose down
```

Remove the container and the image, including the downloaded models:

```
docker compose down --rmi all
```

Optional: clear the leftover build cache:

```
docker builder prune -f
```

## Rebuild the vector database (optional)

The index is already included in `vector_db`. To rebuild it, edit the file paths at the top of `store_vector.py` and run:

```
python store_vector.py
```

Only load index files that you created yourself. The index uses pickle, which is unsafe for files from unknown sources.

## Limitations

- A 3B model on CPU is slow and can give imperfect answers.
- The answer is only as good as the 3 chunks retrieved.
- The API does not return source page numbers yet.
- There is no automated evaluation of answer quality yet.
- This is a demo project. It is not legal or compliance advice.

## Possible next steps

- Return the source page numbers with each answer.
- Add an evaluation set of questions and expected answers.
- Add a re-ranking step after retrieval.
