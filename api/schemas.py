from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class QueryRequest(BaseModel):
    query: str = Field(..., description="The research question or topic to search for.")
    mode: str = Field("search", description="Interaction mode: 'search', 'pdf_qa', 'analysis', or 'followup'.")
    citation_style: str = Field("APA", description="Citation style for generated citations (APA or MLA).")
    memory_limit: int = Field(5, description="Number of previous exchanges to include in context.")

class QueryResponse(BaseModel):
    answer: str = Field(..., description="The final synthesized answer from the agent.")
    citations: List[str] = Field(default_factory=list, description="List of formatted citations for the papers found.")
    research_gaps: Optional[str] = Field(None, description="Identified research gaps in the topic area.")
    suggested_questions: List[str] = Field(default_factory=list, description="Follow-up research questions suggested by the LLM.")
    results: List[Dict[str, Any]] = Field(default_factory=list, description="Raw metadata for the papers found.")

class PDFUploadResponse(BaseModel):
    filename: str
    message: str
    status: str = "success"
