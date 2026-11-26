import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

class MedicalDocumentLoader:
    def __init__(self, data_directory: str):
        self.data_directory = Path(data_directory)

    def _infer_speciality(self, file_name: str) -> str:
        filename = file_name.lower()
        if "padiatric" in filename:
            return "Pediatric"
        elif "derm" in filename:
            return "Dermatology"
        elif "cardio" in filename:
            return "Cardiology"
        else:
            return "General Medicine"

    def _generate_doc_id(self, file_path: str) -> str:
        return hashlib.md5(file_path.stem.encode('utf-8')).hexdigest()

    def load_documents(self) -> List[Document]:
        enriched_docs = []
        print(self.data_directory)
        for pdf_path in self.data_directory.glob('**/*.pdf'):
            try:
                loader = PyPDFLoader(str(pdf_path))
                docs = loader.load()
                doc_id = self._generate_doc_id(pdf_path)
                specialty = self._infer_speciality(pdf_path.name)

                for page_idx, doc in enumerate(docs):
                    doc.metadata.update({
                        "doc_id": doc_id,
                        "source_file": pdf_path.name,
                        "specialty": specialty,
                        "page": page_idx + 1
                    })
                    enriched_docs.append(doc)
                return enriched_docs
            except Exception as e:
                print(f"Error loading {pdf_path}: {e}")



        
