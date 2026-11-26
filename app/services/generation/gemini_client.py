import os 
import time
import logging
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from app.services.generation.prompts import get_clinical_prompt_template
from app.core.guardrails import MedicalSafetyGuardrails

logger = logging.getLogger("services.generation")

class GeminiClinicalGenerationService:
    def __init__(self, model_name: str = "gemini-2.5-flash", temperature: float = 0.0, max_ouput_tokens: int = 512):
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature = temperature, max_output_tokens=max_ouput_tokens, google_api_key=os.getenv("GOOGLE_API_KEY"), max_retries=2)
        self.prompt_template = get_clinical_prompt_template()
        self.output_parser = StrOutputParser()

        self.chain = self.prompt_template | self.llm | self.output_parser

    def format_context(self, documents: List[Document]) -> str :
        formatted_blocks = []
        for idx, doc in enumerate(documents, start=1):
            source = doc.metadata.get("source_file", "Unknown Medical Source")
            specialty = doc.metadata.get("specialty", "General Medicine")
            formatted_blocks.append(
                f"[Document {idx} | Source: {source} | Specialty: {specialty}]\n"
                f"{doc.page_content}\n"
            )
        return "\n--- \n".join(formatted_blocks)
        

    def generate_symptom_analysis(self, query: str, retrieved_docs: List[Document]) -> Dict[str, Any]:
        start_time = time.perf_counter()

        is_emergency, emergency_msg = MedicalSafetyGuardrails.check_emergency_triage(query)

        if is_emergency:
            return {
                "response": emergency_msg,
                "guardrail_triggered": "EMERGENCY_TRIAGE",
                "citations": [],
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2)
            }

        
        if not MedicalSafetyGuardrails.validate_retreived_context(retrieved_docs):
            
            return {
                    "response": (
                        "I cannot provide a clinical assessment because the available medical "
                        "literature does not contain sufficient relevant context for this query. "
                        "Please consult a qualified healthcare professional."
                    ),
                    "guardrail_triggered": "EMPTY_CONTEXT_FALLBACK",
                    "citations": [],
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 2)
                }

        formatted_context = self.format_context(retrieved_docs)

        try:
            llm_response = self.chain.invoke({"context": formatted_context, "query": query})

        except Exception as exc:
            logger.error(f"Gemini API execution failed: {str(exc)}")
            llm_response = (
                "An internal error occurred while processing your clinical request. "
                "Please try again later."
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.info(f"Gemini clinical generation completed in {elapsed_ms}ms")

        citations = [{
                "source_file": doc.metadata.get("source_file"),
                "specialty": doc.metadata.get("specialty"),
                "score": doc.metadata.get("cross_encoder_score", doc.metadata.get("similarity_score"))
            } 
            for doc in retrieved_docs ]

        return {
            "response": llm_response,
            "guardrail_triggered": None,
            "citations": citations,
            "latency_ms": elapsed_ms
        }


        