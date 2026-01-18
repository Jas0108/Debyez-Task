"""Complete RAG system with document ingestion, embeddings, retrieval, and query processing."""
import os
import logging
from typing import List, Dict, Any
from pathlib import Path

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# Embeddings and OCR
from sentence_transformers import SentenceTransformer
import pytesseract
from PIL import Image
import pdf2image

# Weaviate
import weaviate
from weaviate.classes.config import Configure, Property, DataType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGSystem:
    """Complete RAG system with ingestion, retrieval, and query processing."""
    
    def __init__(self, 
                 weaviate_url: str = "http://localhost:8080",
                 llm_model: str = "microsoft/Phi-3-mini-4k-instruct",
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200):
        """Initialize the RAG system."""
        logger.info("Initializing RAG system...")
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Initialize LLM
        logger.info(f"Loading HuggingFace model: {llm_model}")
        try:
            max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "128"))
            max_gen_time = float(os.getenv("MAX_GEN_TIME", "25"))
            tokenizer = AutoTokenizer.from_pretrained(llm_model)
            model = AutoModelForCausalLM.from_pretrained(
                llm_model,
                device_map="auto",  # Uses GPU if available, else CPU
                torch_dtype="auto",
                trust_remote_code=True
            )
            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=max_new_tokens,
                max_time=max_gen_time,
                temperature=0.0,
                do_sample=False,
                return_full_text=False
            )
            self.llm = HuggingFacePipeline(pipeline=pipe)
            logger.info("LLM initialized successfully")
        except Exception as e:
            logger.error(f"Error loading LLM: {e}")
            raise
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        
        # Connect to Weaviate
        self.weaviate_client = self._connect_weaviate(weaviate_url)
        self.class_name = "DocumentChunk"
        self._create_schema()
        
        logger.info("RAG system initialized successfully")
    
    def _connect_weaviate(self, url: str) -> weaviate.client.WeaviateClient:
        """Connect to Weaviate and return client."""
        url_clean = url.replace("http://", "").replace("https://", "")
        if ":" in url_clean:
            host, port_str = url_clean.split(":")
            port = int(port_str)
        else:
            host = url_clean
            port = 8080
        
        client = weaviate.connect_to_local(host=host, port=port)
        logger.info(f"Connected to Weaviate at {url}")
        return client
    
    def _create_schema(self):
        """Create Weaviate schema if it doesn't exist."""
        if self.weaviate_client.collections.exists(self.class_name):
            logger.info(f"Collection {self.class_name} already exists")
            return
        
        try:
            self.weaviate_client.collections.create(
                name=self.class_name,
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="source", data_type=DataType.TEXT),
                    Property(name="page", data_type=DataType.INT),
                    Property(name="chunk_type", data_type=DataType.TEXT),
                ],
                vectorizer_config=Configure.Vectorizer.none(),
            )
            logger.info(f"Created collection {self.class_name}")
        except Exception as e:
            logger.error(f"Error creating schema: {e}")
    
    def _extract_text_from_image(self, image_path: str) -> str:
        """Extract text from image using OCR."""
        try:
            image = Image.open(image_path)
            return pytesseract.image_to_string(image)
        except Exception as e:
            logger.error(f"Error extracting text from image: {e}")
            return ""
    
    def _load_pdf_text(self, file_path: str, source: str) -> List[Document]:
        """Load PDF and extract text using standard extraction."""
        documents = []
        try:
            loader = PyPDFLoader(file_path)
            pdf_docs = loader.load()
            for i, doc in enumerate(pdf_docs):
                doc.metadata.update({
                    "source": source,
                    "page": i + 1,
                    "chunk_type": "text"
                })
                documents.append(doc)
        except Exception as e:
            logger.error(f"Error loading PDF text: {e}")
        return documents
    
    def _load_pdf_ocr(self, file_path: str, source: str) -> List[Document]:
        """Load PDF and extract text using OCR for scanned pages."""
        documents = []
        try:
            images = pdf2image.convert_from_path(file_path)
            for i, image in enumerate(images):
                text = pytesseract.image_to_string(image)
                if text.strip():
                    documents.append(Document(
                        page_content=text,
                        metadata={
                            "source": source,
                            "page": i + 1,
                            "chunk_type": "image"
                        }
                    ))
        except Exception as e:
            logger.error(f"Error loading PDF with OCR: {e}")
        return documents
    
    def _load_pdf(self, file_path: str, source: str) -> List[Document]:
        """Load PDF using both text extraction and OCR."""
        documents = []
        documents.extend(self._load_pdf_text(file_path, source))
        documents.extend(self._load_pdf_ocr(file_path, source))
        return documents
    
    def _load_image(self, file_path: str, source: str) -> List[Document]:
        """Load image file and extract text using OCR."""
        text = self._extract_text_from_image(file_path)
        if not text.strip():
            return []
        
        return [Document(
            page_content=text,
            metadata={"source": source, "page": 1, "chunk_type": "image"}
        )]
    
    def _chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Chunk documents into smaller pieces."""
        chunked_docs = []
        for doc in documents:
            chunks = self.text_splitter.split_documents([doc])
            for chunk in chunks:
                chunk.metadata.update(doc.metadata)
            chunked_docs.extend(chunks)
        return chunked_docs
    
    def ingest_file(self, file_path: str, source: str) -> int:
        """Ingest a file and store in Weaviate.
        
        Returns:
            Number of chunks created
        """
        file_ext = Path(file_path).suffix.lower()
        
        # Load documents based on file type
        if file_ext == ".pdf":
            documents = self._load_pdf(file_path, source)
        elif file_ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
            documents = self._load_image(file_path, source)
        else:
            logger.warning(f"Unsupported file type: {file_ext}")
            return 0
        
        if not documents:
            logger.warning(f"No content extracted from {file_path}")
            return 0
        
        # Chunk documents
        chunked_docs = self._chunk_documents(documents)
        
        # Generate embeddings
        texts = [doc.page_content for doc in chunked_docs]
        embeddings = self.embedding_model.encode(texts, normalize_embeddings=True).tolist()
        
        # Store in Weaviate
        collection = self.weaviate_client.collections.get(self.class_name)
        with collection.batch.dynamic() as batch:
            for doc, embedding in zip(chunked_docs, embeddings):
                batch.add_object(
                    properties={
                        "text": doc.page_content,
                        "source": doc.metadata.get("source", ""),
                        "page": doc.metadata.get("page"),
                        "chunk_type": doc.metadata.get("chunk_type", "text"),
                    },
                    vector=embedding,
                )
        
        logger.info(f"Ingested {len(chunked_docs)} chunks from {source}")
        return len(chunked_docs)
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        """Retrieve relevant documents from Weaviate."""
        try:
            query_vector = self.embedding_model.encode(
                query,
                normalize_embeddings=True,
            ).tolist()

            collection = self.weaviate_client.collections.get(self.class_name)
            response = collection.query.near_vector(
                near_vector=query_vector,
                limit=top_k,
                return_properties=["text", "source", "page", "chunk_type"],
            )

            docs: List[Document] = []
            for obj in getattr(response, "objects", []) or []:
                props = obj.properties or {}
                docs.append(
                    Document(
                        page_content=props.get("text", ""),
                        metadata={
                            "source": props.get("source", ""),
                            "page": props.get("page"),
                            "chunk_type": props.get("chunk_type", "text"),
                        },
                    )
                )

            # Remove duplicates
            seen_texts = set()
            unique_docs: List[Document] = []
            for doc in docs:
                if doc.page_content and doc.page_content not in seen_texts:
                    seen_texts.add(doc.page_content)
                    unique_docs.append(doc)

            logger.info(f"Retrieved {len(unique_docs)} unique documents")
            return unique_docs
        except Exception as e:
            logger.error(f"Error retrieving from Weaviate: {e}")
            return []
    
    def generate_answer(self, context: str, question: str) -> str:
        """Generate answer from context and question."""
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a helpful assistant that answers questions based ONLY on the provided context.
If the context does not contain enough information to answer the question, say so explicitly.
Do not make up information or use knowledge outside the provided context.

Context:
{context}

Question: {question}

Answer based solely on the context above:"""
        )
        
        chain = LLMChain(llm=self.llm, prompt=prompt, verbose=False)
        result = chain.invoke({"context": context, "question": question})
        
        # Extract text from result
        if isinstance(result, dict):
            return result.get("text", result.get("output", str(result))).strip()
        return str(result).strip()
    
    def query(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Query documents using RAG.
        
        Returns:
            Dictionary with answer and sources
        """
        # Retrieve relevant documents
        documents = self.retrieve(question, top_k=top_k)
        
        if not documents:
            return {
                "answer": "No relevant information found in the documents.",
                "sources": []
            }
        
        # Assemble context
        context_parts = []
        for doc in documents:
            source_info = f"[Source: {doc.metadata.get('source', 'unknown')}"
            if doc.metadata.get('page'):
                source_info += f", Page: {doc.metadata['page']}"
            source_info += "]"
            context_parts.append(f"{source_info}\n{doc.page_content}\n")
        
        context = "\n".join(context_parts)

        max_context_chars = int(os.getenv("MAX_CONTEXT_CHARS", "4000"))
        if max_context_chars > 0 and len(context) > max_context_chars:
            context = context[:max_context_chars]
        
        # Generate answer
        answer = self.generate_answer(context, question)
        
        # Extract source metadata
        sources = [
            {
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page"),
                "chunk_type": doc.metadata.get("chunk_type", "text")
            }
            for doc in documents
        ]
        
        return {"answer": answer, "sources": sources}
    
    def close(self):
        """Close connections."""
        if hasattr(self, 'weaviate_client'):
            self.weaviate_client.close()
