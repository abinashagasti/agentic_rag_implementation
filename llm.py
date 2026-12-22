"""The LLM, shared by plain RAG and the agent so the comparison is fair.

It can run in two places, chosen by LLM_PROVIDER in .env:

    LLM_PROVIDER=groq     a large model through Groq's API (the default)
    LLM_PROVIDER=ollama   a small model on this machine: no limits, fully private

LLM_MODEL in .env optionally replaces the provider's default model.
Both return a LangChain chat model, so no other file needs to know which is used.
"""

import os

import groq
import ollama
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

# Groq's free tier allows about 100 requests per day and 8,000 tokens per minute,
# counted separately for each model.
DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "ollama": "qwen3.5:4b"}

MAX_ANSWER_TOKENS = 1500

# What each provider raises when the LLM writes a malformed tool call.
TOOL_CALL_ERRORS = (groq.BadRequestError, ollama.ResponseError)


def get_llm() -> BaseChatModel:
    load_dotenv()  # reads GROQ_API_KEY and the settings above from .env
    provider = os.getenv("LLM_PROVIDER", "groq")
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"LLM_PROVIDER must be 'groq' or 'ollama', not '{provider}'")
    model = os.getenv("LLM_MODEL", DEFAULT_MODELS[provider])

    if provider == "ollama":
        return ChatOllama(
            model=model,
            temperature=0,
            reasoning=False,   # skip the long "thinking" text, which is slow locally
            num_ctx=12288,     # Ollama silently cuts off prompts longer than this
            num_predict=MAX_ANSWER_TOKENS,
        )
    return ChatGroq(
        model=model,
        temperature=0,           # as repeatable as possible
        reasoning_effort="low",  # short internal reasoning, to save tokens
        max_tokens=MAX_ANSWER_TOKENS,
        max_retries=5,           # waits and retries on rate-limit (429) errors
    )
