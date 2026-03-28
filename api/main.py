import os
import uuid
import shutil
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Import agent components
from agent.graph import app as agent_app
from api.schemas import QueryRequest, QueryResponse, PDFUploadResponse
from agent.tools import ingest_pdf

# Load variables
load_dotenv()

# Initialize FastAPI app
api = FastAPI(
    title="Academic Research Assistant Agent",
    description="LangGraph-powered researcher that searches multiple academic APIs and performs RAG on PDFs.",
    version="1.0.0"
)

# Enable CORS for frontend
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Persistent in-memory session memory (resets on server restart)
# In a real app, this would be per-session (e.g. via cookies or session ID)
session_memory: List[Dict[str, Any]] = []

@api.get("/")
async def root():
    return {"message": "Academic Research Assistant API is running.", "docs": "/docs"}

@api.post("/query", response_model=QueryResponse)
async def query_agent(request: QueryRequest):
    """Processes a text-based research query using the LangGraph agent."""
    global session_memory
    
    # Run the agent graph
    try:
        inputs = {
            "query": request.query,
            "memory": session_memory,
            "intent": request.mode
        }
        
        # Invoke LangGraph
        result = agent_app.invoke(inputs)
        
        # Update session memory
        session_memory = result.get("memory", session_memory)
        
        return QueryResponse(
            answer=result.get("final_answer", ""),
            citations=result.get("citations", []),
            research_gaps=result.get("analysis_output", ""),
            suggested_questions=result.get("suggested_questions", []),
            results=result.get("search_results", [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api.post("/upload-pdf", response_model=PDFUploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Uploads and indexes a PDF file for RAG (pdf_qa) mode."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    
    # Create temp directory if not exists
    os.makedirs("data/temp", exist_ok=True)
    file_path = f"data/temp/{file.filename}"
    
    try:
        # Save file locally
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Index the PDF (RAG Pipeline)
        message = ingest_pdf(file_path)
        
        return PDFUploadResponse(
            filename=file.filename,
            message=message
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api.delete("/reset")
async def reset_session():
    """Clears the session memory and starts a fresh conversation."""
    global session_memory
    session_memory = []
    return {"message": "Session history cleared."}

@api.get("/history")
async def get_history():
    """Returns the current conversational memory."""
    return {"history": session_memory}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(api, host="0.0.0.0", port=8000)
