from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uuid
import traceback

from chatbot import get_response, get_provider_info
from memory_store import clear_memory, get_history, active_session_count

app = FastAPI(title="KD Chatbot Microservice")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    system_prompt: Optional[str] = None

class ChatResponse(BaseModel):
    reply: str
    session_id: str

@app.get("/")
def health_check():
    return {
        "status": "✅ KD Chatbot running",
        "provider": get_provider_info(),
        "active_sessions": active_session_count(),
    }

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    system_prompt = req.system_prompt or "You are a helpful, friendly plant disease detect assistant. Keep answers concise."

    try:
        print(f"\n📩 Message: '{req.message}' | Session: {session_id}")
        
        reply = get_response(
            user_message=req.message,
            session_id=session_id,
            system_prompt=system_prompt
        )
        
        print(f"✅ Reply: '{reply[:80]}...'")
        return ChatResponse(reply=reply, session_id=session_id)

    except Exception as e:
        # Print FULL traceback in terminal so we can see exactly what broke
        print("\n❌ ERROR in /chat:")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clear/{session_id}")
def clear_session(session_id: str):
    clear_memory(session_id)
    return {"status": "cleared", "session_id": session_id}

@app.get("/history/{session_id}")
def get_chat_history(session_id: str):
    history = get_history(session_id)
    return {"session_id": session_id, "messages": history}

@app.get("/info")
def provider_info():
    return get_provider_info()