import time
import logging
from fastapi import APIRouter, HTTPException, status
from app.schemas.request import SymptomQueryRequest
from app.schemas.response import ClinicalQueryResponse, CitationMetadata
from app.services.retrieval.reranker import MedicalRerankingRetrieverService
from app.services.generation.gemini_client import GeminiClinicalGenerationService

logger = logging.getLogger("api.v1.chat")
router = APIRouter()

# In a full enterprise app, these services can be injected via FastAPI dependencies (Depends)
# Here we reference the initialized service instances
retrieval_service = MedicalRerankingRetrieverService()
generation_service = GeminiClinicalGenerationService()

"""def initialize_services(retriever: MedicalRerankingRetrieverService, generator: GeminiClinicalGenerationService):
    "Hooks initialized services into the router at application startup."
    global retrieval_service, generation_service
    retrieval_service = retriever
    generation_service = generator"""

@router.post(
    "/chat",
    response_model=ClinicalQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute Grounded Clinical Symptom Analysis"
)
async def analyze_symptoms(payload: SymptomQueryRequest):
    """
    Executes the two-stage retrieval pipeline and Gemini clinical analysis.
    Monitors latency to ensure SLA compliance under 200ms.
    """
    start_time = time.perf_counter()
    """initialize_services(MedicalRerankingRetrieverService(),GeminiClinicalGenerationService())"""
    if not retrieval_service or not generation_service:
        logger.critical("RAG services are not initialized.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI Medical Assistant backend services are temporarily unavailable."
        )

    try:
        # 1. Fetch and rerank relevant medical literature chunks
        retrieved_docs = retrieval_service.get_relevant_clinical_context(
            query=payload.query
        )

        # 2. Generate grounded clinical answer with emergency triage & safety guardrails
        gen_result = generation_service.generate_symptom_analysis(
            query=payload.query,
            retrieved_docs=retrieved_docs
        )

    except Exception as exc:
        logger.error(f"Error executing RAG chat endpoint: {str(exc)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the clinical assessment."
        )

    # 3. Calculate total round-trip latency
    total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    logger.info(f"Query processed in {total_latency_ms}ms | Guardrail: {gen_result.get('guardrail_triggered')}")

    # 4. Map citations to validated schema
    citations = [
        CitationMetadata(
            source_file=c.get("source_file"),
            specialty=c.get("specialty"),
            score=c.get("score")
        )
        for c in gen_result.get("citations", [])[:payload.max_citations]
    ]

    return ClinicalQueryResponse(
        response=gen_result["response"],
        guardrail_triggered=gen_result.get("guardrail_triggered"),
        citations=citations,
        latency_ms=total_latency_ms
    )