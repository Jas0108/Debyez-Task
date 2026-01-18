# Document RAG Application

A production-ready document question-answering system using LangChain, Weaviate, and local LLM inference with HuggingFace Transformers.

## Features

- **Document Ingestion**: Supports PDF files with OCR for scanned documents and images
- **Vector Storage**: Uses Weaviate for efficient similarity search
- **Local Inference**: Runs embeddings and LLM locally (no cloud dependencies)
- **FastAPI**: RESTful API for document ingestion and querying
- **Dockerized**: Fully containerized with docker-compose

## Project Structure

```       
project-root/
├── api.py              # FastAPI application and endpoints
├── rag_system.py       # Core RAG logic (ingestion, retrieval, LLM)
├── docker/
│   └── Dockerfile       # Application Dockerfile
├── docker-compose.yml   # Service orchestration
├── requirements.txt     # Python dependencies
├── data/               # Data directory for uploads
└── README.md           # This file
```
## Quick Start

### 1. Start Services

```bash
# Start Weaviate and API services (includes LLM)
docker-compose up -d
```

The application will automatically download and load:
- Weaviate vector database
- Sentence-transformers embedding model

**Note**: First startup may take 5-10 minutes for model downloads.

### 2. Verify Services

```bash
# Check container status
docker-compose ps

# Check Weaviate
curl http://localhost:8080/v1/meta

# Check API health (may take 2-3 minutes to start)
curl http://localhost:8000/health
```

## Usage

### Ingest Documents

```bash
# Upload a PDF document
curl -X POST "http://localhost:8000/ingest" \
  -F "file=@/path/to/document.pdf" \
  -F "source=my_document"
```

### Query Documents

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic of the document?"
  }'
```

## API Endpoints

- `GET /` - API information
- `GET /health` - Health check with RAG status
- `POST /ingest` - Ingest a document (multipart/form-data)
- `POST /query` - Query documents (JSON)

### Query Request Schema

```json
{
  "question": "Your question here"
}
```

### Query Response Schema

```json
{
  "answer": "Generated answer based on retrieved context",
  "sources": [
    {
      "source": "document.pdf",
      "page": 1,
      "chunk_type": "text"
    }
  ]
}
```

## Configuration

Environment variables can be set in `docker-compose.yml` under `rag-api`:

| Variable | Default | Description |
|----------|---------|-------------|
| `WEAVIATE_URL` | `http://weaviate:8080` | Weaviate endpoint |
| `LLM_MODEL` | `microsoft/Phi-3-mini-4k-instruct` | HuggingFace model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |


## Troubleshooting

### API Connection Issues

If API is not responding:

1. Check container status: `docker-compose ps`
2. Check API logs: `docker-compose logs rag-api`
3. Wait 2-3 minutes for model loading (first startup)
4. Verify port 8000 is not in use

### Weaviate Connection Issues

1. Check if Weaviate is running: `curl http://localhost:8080/v1/meta`
2. Check logs: `docker-compose logs weaviate`

### Slow Query Responses

- The system uses local LLM inference on CPU, which can be slow.
- Adjust performance tuning variables in `docker-compose.yml`.
- For sub-5s responses, consider GPU or a smaller model.

## Stopping Services

```bash
docker-compose down
```

To remove volumes (deletes all data):
```bash
docker-compose down -v
```

## Deployment

### Build and Push (optional)

If you want to deploy the image to a registry:

```bash
# Build the image
docker build -t your-registry/rag-api:latest -f docker/Dockerfile .

# Push to registry
docker push your-registry/rag-api:latest
```

### Data Persistence

- Weaviate data: `weaviate_data` volume
- HuggingFace cache: `hf_cache` volume

Ensure these are backed up or replicated in production.


