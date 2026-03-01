"""
memory_store.py
---------------
Simple per-session message history.
Uses new LangChain message objects (HumanMessage, AIMessage).
"""

from langchain_core.messages import HumanMessage, AIMessage
import time

# { session_id: { "messages": [...], "last_used": timestamp } }
_sessions: dict = {}

SESSION_TIMEOUT = 7200  # 2 hours


def get_memory(session_id: str) -> list:
    """Get conversation history as list of LangChain message objects."""
    _cleanup_expired()

    if session_id not in _sessions:
        _sessions[session_id] = {
            "messages": [],
            "last_used": time.time()
        }
    else:
        _sessions[session_id]["last_used"] = time.time()

    # Return last 20 messages (10 exchanges) to avoid token limits
    return _sessions[session_id]["messages"][-20:]


def save_message(session_id: str, role: str, content: str):
    """Save a message to session history."""
    if session_id not in _sessions:
        _sessions[session_id] = {"messages": [], "last_used": time.time()}

    if role == "human":
        _sessions[session_id]["messages"].append(HumanMessage(content=content))
    else:
        _sessions[session_id]["messages"].append(AIMessage(content=content))

    _sessions[session_id]["last_used"] = time.time()


def clear_memory(session_id: str):
    """Clear a session."""
    if session_id in _sessions:
        del _sessions[session_id]


def get_history(session_id: str) -> list:
    """Get history as plain dicts for the API response."""
    if session_id not in _sessions:
        return []

    result = []
    for msg in _sessions[session_id]["messages"]:
        result.append({
            "role": "user" if isinstance(msg, HumanMessage) else "assistant",
            "content": msg.content
        })
    return result


def _cleanup_expired():
    now = time.time()
    expired = [
        sid for sid, data in _sessions.items()
        if now - data["last_used"] > SESSION_TIMEOUT
    ]
    for sid in expired:
        del _sessions[sid]


def active_session_count() -> int:
    return len(_sessions)