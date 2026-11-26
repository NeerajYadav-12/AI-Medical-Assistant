# scripts/run_ingestion.py
import os
import sys
import logging
from dotenv import load_dotenv

# Ensure the app root is in Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.ingestion.loader import MedicalDocumentLoader
from app.services.ingestion.chunker import ClinicalChunker
from app.services.ingestion.embedder import PineconeIngestionPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("local.ingest")

def main():
    load_dotenv()
    index_name = os.getenv("PINECONE_INDEX_NAME", "medical-assistant-index")
    data_dir = "./data/medical_literature"  # Place sample PDF docs in this directory

    logger.info(f"Step 1: Loading documents from {data_dir}...")
    loader = MedicalDocumentLoader(data_directory=data_dir)
    docs = loader.load_documents()
    logger.info(f"Loaded {len(docs)} document pages.")

    logger.info("Step 2: Dynamically chunking documents...")
    chunker = ClinicalChunker(chunk_size=600, chunk_overlap=100)
    chunked_docs = chunker.chunk_documents(docs)
    logger.info(f"Generated {len(chunked_docs)} semantic clinical chunks.")

    logger.info(f"Step 3: Generating embeddings & upserting to Pinecone index '{index_name}'...")
    pipeline = PineconeIngestionPipeline(index_name=index_name)
    upserted_count = pipeline.upsert_in_batches(chunked_docs, batch_size=50)
    logger.info(f"Success! Upserted {upserted_count} chunks into Pinecone.")

if __name__ == "__main__":
    main()