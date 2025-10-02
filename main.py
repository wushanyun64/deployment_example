from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Annotated, List, Optional
from typing_extensions import TypedDict
from datetime import datetime

import sys
sys.path.append('.')
from src.search_agent.agent import SearchAgent

# Pydantic models for API
class ChatMessage(BaseModel):
    role: str
    content: str
    timestamp: Optional[datetime] = None

class QueryRequest(BaseModel):
    message: str
    thread_id: Optional[str] = None

class QueryResponse(BaseModel):
    response: str
    thread_id: str
    messages: List[ChatMessage]

class HealthResponse(BaseModel):
    status: str
    message: str

# Initialize the search agent
search_agent = SearchAgent()

# Initialize FastAPI app
app = FastAPI(
    title="Search Agent API",
    description="A FastAPI wrapper for LangGraph search agent",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_model=HealthResponse, status_code=200)
async def root():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy", 
        message="Search Agent API is running"
    )


@app.post("/query", response_model=QueryResponse)
async def query_agent(request: QueryRequest):
    """Query the search agent."""
    try:
        response, thread_id, history = search_agent.query(
            request.message, 
            request.thread_id
        )
        
        return QueryResponse(
            response=response,
            thread_id=thread_id,
            messages=[
                ChatMessage(**msg) for msg in history
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.get("/conversation/{thread_id}", response_model=List[ChatMessage])
async def get_conversation_history(thread_id: str):
    """Get conversation history for a specific thread."""
    try:
        history = search_agent._get_conversation_history(thread_id)
        return [ChatMessage(**msg) for msg in history]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting conversation history: {str(e)}")

@app.delete("/conversation/{thread_id}")
async def clear_conversation(thread_id: str):
    """Clear conversation history for a specific thread."""
    ...

if __name__ == "__main__":
    import os
    import uvicorn
    
    # Different configs based on environment
    if os.getenv("ENVIRONMENT") == "production":
        uvicorn.run(app, host="0.0.0.0", port=8000, workers=4)
    else:
        uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)