from typing import Optional
from pydantic import BaseModel, Field

class SymptomQueryRequest(BaseModel):
    """
    Validates incoming medical queries from users or client applications.
    """
    query: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="The user's symptom description or clinical question.",
        examples=["What is the pediatric dosing guideline for amoxicillin in severe otitis media?"]
    )
    specialty_filter: Optional[str] = Field(
        default=None,
        description="Optional clinical specialty filter (e.g., 'Pediatrics', 'Dermatology', 'General Medicine')."
    )
    max_citations: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of literature citations to return."
    )