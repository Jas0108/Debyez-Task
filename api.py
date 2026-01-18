"""FastAPI backend for RAG system."""
import os
import logging
import tempfile
import shutil
import asyncio
import time
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field

from rag_system import RAGSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Document RAG API",
    description="Document question-answering system with RAG",
    version="1.0.0"
)

# Global RAG system instance
rag: Optional[RAGSystem] = None
rag_init_error: Optional[str] = None
rag_init_task: Optional[asyncio.Task] = None
rag_init_started_at: Optional[float] = None


# Pydantic schemas
class QueryRequest(BaseModel):
    question: str = Field(..., description="User question")


class SourceMetadata(BaseModel):
    source: str
    page: Optional[int] = None
    chunk_type: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceMetadata] = Field(default_factory=list)


class IngestResponse(BaseModel):
    status: str
    message: str
    chunks_created: int
    source: str


@app.on_event("startup")
async def startup():
    """Initialize RAG system on startup."""
    global rag, rag_init_error, rag_init_task, rag_init_started_at
    logger.info("Scheduling RAG system initialization...")
    rag_init_started_at = time.time()

    async def _init_rag():
        global rag, rag_init_error
        try:
            logger.info("Initializing RAG system (background)...")
            weaviate_url = os.getenv("WEAVIATE_URL", "http://localhost:8080")
            llm_model = os.getenv("LLM_MODEL", "microsoft/Phi-3-mini-4k-instruct")
            embedding_model = os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            )

            # Important: RAGSystem initialization is CPU/network heavy (model downloads, torch load).
            # Run it in a worker thread so we don't block the event loop and prevent startup.
            rag_instance = await asyncio.to_thread(
                RAGSystem,
                weaviate_url=weaviate_url,
                llm_model=llm_model,
                embedding_model=embedding_model,
            )
            rag = rag_instance
            rag_init_error = None
            logger.info("RAG system initialized")
        except Exception as e:
            rag_init_error = str(e)
            logger.exception("RAG system initialization failed")

    rag_init_task = asyncio.create_task(_init_rag())


@app.on_event("shutdown")
async def shutdown():
    """Cleanup on shutdown."""
    global rag, rag_init_task
    if rag_init_task and not rag_init_task.done():
        rag_init_task.cancel()
    if rag:
        rag.close()


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Document RAG API",
        "version": "1.0.0",
        "endpoints": {
            "ingest": "POST /ingest",
            "query": "POST /query"
        }
    }


@app.get("/health")
async def health():
    """Health check."""
    elapsed_s: Optional[float] = None
    if rag_init_started_at is not None:
        elapsed_s = round(time.time() - rag_init_started_at, 1)

    if rag_init_error:
        return {
            "status": "error",
            "rag_initialized": False,
            "error": rag_init_error,
            "init_seconds": elapsed_s,
            "init_task_done": bool(rag_init_task and rag_init_task.done()),
        }
    if rag is None:
        return {
            "status": "starting",
            "rag_initialized": False,
            "init_seconds": elapsed_s,
            "init_task_done": bool(rag_init_task and rag_init_task.done()),
        }
    return {
        "status": "healthy",
        "rag_initialized": rag is not None
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    source: Optional[str] = None
):
    """Ingest a document."""
    if rag_init_error:
        raise HTTPException(status_code=503, detail=f"RAG init failed: {rag_init_error}")
    if not rag:
        raise HTTPException(status_code=503, detail="RAG system is still starting")
    
    if not source:
        source = file.filename or "unknown"
    
    temp_file = None
    try:
        suffix = os.path.splitext(file.filename)[1] if file.filename else ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            temp_file = tmp.name
        
        logger.info(f"Ingesting document: {source}")
        chunks_created = rag.ingest_file(temp_file, source)
        
        if chunks_created == 0:
            raise HTTPException(status_code=400, detail="No content extracted from document")
        
        return IngestResponse(
            status="success",
            message="Document ingested successfully",
            chunks_created=chunks_created,
            source=source
        )
    except Exception as e:
        logger.error(f"Error ingesting document: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_file and os.path.exists(temp_file):
            os.unlink(temp_file)


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query documents."""
    if rag_init_error:
        raise HTTPException(status_code=503, detail=f"RAG init failed: {rag_init_error}")
    if not rag:
        raise HTTPException(status_code=503, detail="RAG system is still starting")
    
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        logger.info(f"Processing query: {request.question}")

        top_k = int(os.getenv("TOP_K", "3"))
        result = rag.query(request.question, top_k=top_k)
        
        sources = [SourceMetadata(**s) for s in result.get("sources", [])]
        
        return QueryResponse(
            answer=result["answer"],
            sources=sources
        )
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
