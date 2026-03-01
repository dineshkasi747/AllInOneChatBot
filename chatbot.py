import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from memory_store import get_memory, save_message

load_dotenv()

PROVIDER = os.getenv("PROVIDER", "groq").lower()

def _load_llm():
    if PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama3-8b-8192"),
            temperature=0.7,
            groq_api_key=os.getenv("GROQ_API_KEY"),
        )
    elif PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
            temperature=0.7,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )
    elif PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            temperature=0.7,
        )
    else:
        raise ValueError(f"Unknown provider: {PROVIDER}")

print(f"🤖 Loading chatbot: {PROVIDER.upper()}")
llm = _load_llm()
print(f"✅ Chatbot ready!")

def get_response(user_message: str, session_id: str, system_prompt: str = "You are a helpful, friendly assistant. Keep answers concise.") -> str:
    history = get_memory(session_id)

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

    chain = prompt | llm

    response = chain.invoke({
        "input": user_message,
        "chat_history": history
    })

    # Save to memory for next message
    save_message(session_id, "human", user_message)
    save_message(session_id, "ai", response.content)

    return response.content   # <-- .content is the actual text

def get_provider_info() -> dict:
    return {
        "provider": PROVIDER,
        "model": os.getenv(f"{PROVIDER.upper()}_MODEL", "llama3-8b-8192"),
        "cost": "FREE ✅"
    }