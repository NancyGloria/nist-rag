import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()
MODELS_FILE = Path(__file__).parent / "models.yaml"
GROQ_OPENAI_URL = "https://api.groq.com/openai/v1"


def load_models():
    with open(MODELS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def describe(role):
    cfg = load_models()[role]
    return f"{cfg['provider']}:{cfg['model']}"


def get_chat_model(role):
    """Chat model for a role ('generator' or 'judge'), built from models.yaml."""
    cfg = load_models()[role]
    provider, model = cfg["provider"], cfg["model"]
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=0, max_retries=3, timeout=45)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=0, num_ctx=4096)
    raise ValueError(f"Unknown provider '{provider}' for role '{role}'")


def get_ragas_llm(model=None, max_tokens=None):
    """Judge model for RAGAS, using Groq's OpenAI-compatible endpoint."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    cfg = load_models()["judge"]
    if cfg["provider"] != "groq":
        raise ValueError("The RAGAS judge currently supports provider 'groq' only.")
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY not found. Check your .env file.")
    client = AsyncOpenAI(api_key=key, base_url=GROQ_OPENAI_URL, max_retries=3, timeout=60)
    limit = max_tokens or cfg.get("max_tokens", 4096)
    return llm_factory(model or cfg["model"], client=client, max_tokens=limit)