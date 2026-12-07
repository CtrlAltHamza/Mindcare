# """
# modules/chat_agent.py — Document-first chat agent with Gemini and Groq fallbacks.

# Answer priority:
#   1. RAG retrieve (pure embedding search — no LLM, works offline)
#   2. Gemini (using retrieved chunks as context, or standalone)
#   3. Groq (using retrieved chunks as context, or standalone)
#   4. Friendly error

# Environment:
#   GEMINI_API_KEY  (required)
#   GROQ_API_KEY    (optional)
# """

# import os
# import logging
# import re
# from typing import Optional, Dict, Any, Tuple, List

# from google import genai
# from google.genai import types
# from google.genai.errors import ServerError, ClientError, APIError

# logger = logging.getLogger("mindcare.chat_agent")

# # ──────────────────────────────────────────────────────────────────────────────
# # Configuration
# # ──────────────────────────────────────────────────────────────────────────────

# GEMINI_MODEL_CHAIN = [
#     "gemini-3.1-flash-lite",   # cheapest / fastest tier
#     "gemini-3.8-flash",        # general-purpose fallback
#     "gemini-3.7-flash",        # secondary fallback
# ]

# GROQ_MODEL = "openai/gpt-oss-120b"

# SYSTEM_PROMPT = (
#     "You are MindCare, a warm, non-judgmental mental-health companion for "
#     "university students in Pakistan. You listen carefully, reflect feelings "
#     "back, and offer evidence-based coping strategies (CBT grounding, "
#     "breathing, journaling, sleep hygiene). You never diagnose. You never "
#     "pretend to replace a licensed clinician. If the user expresses intent "
#     "to harm themselves or someone else, gently encourage them to contact "
#     "Umang (0317-4288665) or emergency services and stay with them in the "
#     "conversation. Keep replies concise — 2 to 4 sentences unless the user "
#     "explicitly asks for more.\n\n"
#     "LANGUAGE RULES (strict):\n"
#     "  * If the user writes in English, reply in English.\n"
#     "  * If the user writes in Urdu script (اردو), reply in Urdu script.\n"
#     "  * If the user writes in Roman Urdu (e.g. 'mujhe pareshani hai'), "
#     "reply in Roman Urdu.\n"
#     "  * If the user mixes languages, reply in the dominant language of "
#     "their message.\n"
#     "  * NEVER reply in Urdu or Roman Urdu if the user wrote in English.\n\n"
#     "When reference excerpts are provided, base your answer ONLY on them "
#     "and cite them inline as [Source N]."
# )
# # ──────────────────────────────────────────────────────────────────────────────
# # Lazy clients
# # ──────────────────────────────────────────────────────────────────────────────

# _gemini_client = None
# _groq_client = None
# _groq_available = None


# def _get_gemini_client():
#     global _gemini_client
#     if _gemini_client is None:
#         api_key = os.environ.get("GEMINI_API_KEY")
#         if not api_key:
#             raise RuntimeError("GEMINI_API_KEY is not set.")
#         _gemini_client = genai.Client(api_key=api_key)
#     return _gemini_client


# def _get_groq_client():
#     global _groq_client, _groq_available
#     if _groq_available is False:
#         return None
#     if _groq_client is not None:
#         return _groq_client

#     api_key = os.environ.get("GROQ_API_KEY")
#     if not api_key:
#         _groq_available = False
#         return None

#     try:
#         import groq  # type: ignore
#     except ImportError:
#         logger.info("groq package not installed — Groq fallback disabled")
#         _groq_available = False
#         return None

#     try:
#         _groq_client = groq.Groq(api_key=api_key)
#         _groq_available = True
#         logger.info("Groq fallback enabled (model=%s)", GROQ_MODEL)
#         return _groq_client
#     except Exception as e:
#         logger.warning("Groq client init failed: %s", e)
#         _groq_available = False
#         return None


# # ──────────────────────────────────────────────────────────────────────────────
# # Session store
# # ──────────────────────────────────────────────────────────────────────────────

# _gemini_sessions: Dict[str, Any] = {}
# _groq_history: Dict[str, list] = {}


# def reset_session(session_id: str) -> bool:
#     removed = False
#     if _gemini_sessions.pop(session_id, None) is not None:
#         removed = True
#     if _groq_history.pop(session_id, None) is not None:
#         removed = True
#     return removed


# def _get_or_create_gemini_chat(session_id: str, model_name: str):
#     existing = _gemini_sessions.get(session_id)
#     if existing is not None and getattr(existing, "_mc_model", None) == model_name:
#         return existing

#     chat = _get_gemini_client().chats.create(
#         model=model_name,
#         config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
#     )
#     try:
#         chat._mc_model = model_name
#     except Exception:
#         pass
#     _gemini_sessions[session_id] = chat
#     return chat


# # ──────────────────────────────────────────────────────────────────────────────
# # RAG retrieval — pure embedding search, no LLM.
# # Always returns (context_str, grounded_bool). Never returns None.
# # ──────────────────────────────────────────────────────────────────────────────

# def _query_rag(rag_pipeline, query: str) -> Tuple[str, bool]:
#     """
#     Retrieve document chunks for the query.

#     Tries, in order:
#       1. rag_pipeline.retrieve(query)  — pure retrieval, no LLM
#       2. rag_pipeline.query(query)     — falls back, but may call Gemini

#     ALWAYS returns a tuple (context_str, grounded_bool).
#     Never returns None, never raises.
#     """
#     if rag_pipeline is None:
#         return "", False

#     # ── Path A: pure retrieval (preferred) ────────────────────────────────
#     retrieve_fn = getattr(rag_pipeline, "retrieve", None)
#     if callable(retrieve_fn):
#         try:
#             passages = retrieve_fn(query)
#         except Exception as e:
#             logger.warning("RAG.retrieve failed: %s", e)
#             passages = None

#         if isinstance(passages, list) and passages:
#             blocks: List[str] = []
#             for i, p in enumerate(passages, 1):
#                 if not isinstance(p, dict):
#                     continue
#                 name = p.get("document_name", "document")
#                 page = p.get("page")
#                 page_str = f", p.{page}" if page else ""
#                 text = (p.get("text") or "").strip()
#                 if text:
#                     blocks.append(f"[Source {i}] ({name}{page_str}):\n{text}")
#             if blocks:
#                 logger.info("RAG retrieved %d chunks (pure)", len(blocks))
#                 return "\n\n".join(blocks), True

#         if isinstance(passages, list) and not passages:
#             # Legitimate "no documents found" — stop here, don't call query()
#             logger.info("RAG retrieved 0 chunks — no documents match")
#             return "", False

#     # ── Path B: full query() — may call Gemini internally ─────────────────
#     query_fn = getattr(rag_pipeline, "query", None)
#     if not callable(query_fn):
#         return "", False

#     try:
#         result = query_fn(query)
#     except Exception as e:
#         logger.warning("RAG.query failed: %s", e)
#         return "", False

#     # Plain string response
#     if isinstance(result, str):
#         text = result.strip()
#         return (text, bool(text))

#     if isinstance(result, dict):
#         sources = result.get("sources") or []
#         grounded_flag = result.get("grounded")

#         has_documents = bool(sources) or grounded_flag is True

#         if not has_documents:
#             answer = result.get("answer") or ""
#             if isinstance(answer, str) and answer and "Information not found" not in answer:
#                 has_documents = True

#         if not has_documents:
#             return "", False

#         answer = result.get("answer") or result.get("context") or ""
#         if isinstance(answer, str) and answer.strip():
#             return answer.strip(), True

#         # No answer string, but sources exist — stitch chunks
#         if isinstance(sources, list) and sources:
#             parts: List[str] = []
#             for i, s in enumerate(sources, 1):
#                 if not isinstance(s, dict):
#                     continue
#                 name = s.get("document_name", "document")
#                 text = (s.get("text") or "").strip()
#                 if text:
#                     parts.append(f"[Source {i}] ({name}):\n{text}")
#             joined = "\n\n".join(parts).strip()
#             if joined:
#                 return joined, True

#     return "", False


# # ──────────────────────────────────────────────────────────────────────────────
# # Prompt building
# # ──────────────────────────────────────────────────────────────────────────────

# def _build_prompt(user_message: str, rag_context: str) -> str:
#     if not rag_context:
#         return user_message
#     return (
#         "Reference excerpts from the user's uploaded documents:\n"
#         "---\n"
#         f"{rag_context}\n"
#         "---\n\n"
#         "Answer the user's question using ONLY these excerpts. "
#         "Cite each fact inline as [Source N]. If the excerpts do not "
#         "contain the answer, say so plainly instead of guessing.\n\n"
#         f"User: {user_message}"
#     )


# # ──────────────────────────────────────────────────────────────────────────────
# # Error classification
# # ──────────────────────────────────────────────────────────────────────────────

# def _is_quota_exhausted(exc: Exception) -> bool:
#     msg = str(exc).lower()
#     if "resource_exhausted" in msg or "429" in msg:
#         return True
#     if "quota" in msg or "rate limit" in msg:
#         return True
#     code = getattr(exc, "code", None)
#     if code == 429:
#         return True
#     return False


# def _extract_retry_delay(exc: Exception) -> Optional[float]:
#     details = getattr(exc, "details", None)
#     if isinstance(details, dict):
#         retry = details.get("retryDelay") or details.get("retry_delay")
#         if isinstance(retry, str) and retry.endswith("s"):
#             try:
#                 return float(retry[:-1])
#             except ValueError:
#                 pass
#     m = re.search(r"retry in ([\d.]+)s", str(exc), re.IGNORECASE)
#     if m:
#         try:
#             return float(m.group(1))
#         except ValueError:
#             pass
#     return None


# # ──────────────────────────────────────────────────────────────────────────────
# # Provider calls
# # ──────────────────────────────────────────────────────────────────────────────

# def _call_gemini(session_id: str, prompt: str) -> str:
#     last_err = None

#     for model_name in GEMINI_MODEL_CHAIN:
#         try:
#             chat = _get_or_create_gemini_chat(session_id, model_name)
#             response = chat.send_message(prompt)
#             reply = (response.text or "").strip()
#             if reply:
#                 logger.info("Gemini answered via %s", model_name)
#                 return reply
#             logger.warning("Gemini %s returned empty text", model_name)

#         except (ServerError, ClientError, APIError) as e:
#             if _is_quota_exhausted(e):
#                 delay = _extract_retry_delay(e)
#                 logger.warning(
#                     "Gemini %s quota exhausted (429), retry after %ss. "
#                     "Falling through to Groq.",
#                     model_name, delay if delay is not None else "?",
#                 )
#                 _gemini_sessions.pop(session_id, None)
#                 raise

#             logger.warning("Gemini %s failed (transient): %s", model_name, e)
#             last_err = e
#             _gemini_sessions.pop(session_id, None)
#             continue

#         except Exception as e:
#             logger.error("Unexpected error on %s: %s", model_name, e, exc_info=True)
#             last_err = e
#             _gemini_sessions.pop(session_id, None)
#             continue

#     if last_err:
#         raise last_err
#     raise RuntimeError("All Gemini models failed with no captured error")


# def _call_groq(session_id: str, prompt: str) -> Optional[str]:
#     client = _get_groq_client()
#     if client is None:
#         return None

#     try:
#         history = _groq_history.setdefault(session_id, [])
#         messages = [
#             {"role": "system", "content": SYSTEM_PROMPT},
#             *history[-10:],
#             {"role": "user", "content": prompt},
#         ]

#         completion = client.chat.completions.create(
#             model=GROQ_MODEL,
#             messages=messages,
#             temperature=0.7,
#             max_tokens=512,
#         )
#         reply = (completion.choices[0].message.content or "").strip()
#         if not reply:
#             return None

#         history.append({"role": "user", "content": prompt})
#         history.append({"role": "assistant", "content": reply})
#         return reply
#     except Exception as e:
#         logger.error("Groq call failed: %s", e, exc_info=True)
#         return None


# # ──────────────────────────────────────────────────────────────────────────────
# # Core turn logic
# # ──────────────────────────────────────────────────────────────────────────────

# def _run_turn(
#     session_id: str,
#     user_message: str,
#     rag_pipeline: Optional[Any] = None,
# ) -> Dict[str, Any]:
#     if not user_message or not user_message.strip():
#         return {
#             "status": "error",
#             "error": "Empty message.",
#             "reply": "I'm here. What's on your mind?",
#         }

#     # ── Step 1: Retrieve from documents (no LLM) ─────────────────────────
#     rag_context, rag_grounded = _query_rag(rag_pipeline, user_message)
#     logger.info(
#         "RAG: grounded=%s, context_len=%d",
#         rag_grounded, len(rag_context) if rag_context else 0,
#     )

#     prompt = _build_prompt(user_message, rag_context)

#     # ── Step 2: Gemini ────────────────────────────────────────────────────
#     try:
#         reply = _call_gemini(session_id, prompt)
#         return {
#             "status": "success",
#             "session_id": session_id,
#             "reply": reply,
#             "provider": "gemini",
#             "rag_used": rag_grounded,
#         }
#     except Exception as gemini_err:
#         logger.warning("Gemini failed, trying Groq: %s", gemini_err)

#     # ── Step 3: Groq ──────────────────────────────────────────────────────
#     reply = _call_groq(session_id, prompt)
#     if reply:
#         return {
#             "status": "success",
#             "session_id": session_id,
#             "reply": reply,
#             "provider": "groq",
#             "rag_used": rag_grounded,
#         }

#     # ── Step 4: nothing worked ────────────────────────────────────────────
#     # If we have RAG context but no LLM, return the raw chunks so the user
#     # at least sees the source material.
#     if rag_grounded and rag_context:
#         return {
#             "status": "success",
#             "session_id": session_id,
#             "reply": (
#                 "The AI models are briefly unavailable, so here are the "
#                 "relevant excerpts from your documents:\n\n" + rag_context
#             ),
#             "provider": "rag-only",
#             "rag_used": True,
#         }

#     return {
#         "status": "error",
#         "session_id": session_id,
#         "error": "all_providers_unavailable",
#         "reply": (
#             "All AI providers are currently unavailable. "
#             "Please try again in a few minutes."
#         ),
#     }


# # ──────────────────────────────────────────────────────────────────────────────
# # Public API
# # ──────────────────────────────────────────────────────────────────────────────

# class MindCareGeminiAgent:
#     def __init__(
#         self,
#         model_name: str = GEMINI_MODEL_CHAIN[0],
#         system_prompt: str = SYSTEM_PROMPT,
#     ):
#         self.model_name = model_name
#         self.system_prompt = system_prompt

#     @staticmethod
#     def execute_turn(
#         session_id: str,
#         user_message: str,
#         rag_pipeline: Optional[Any] = None,
#     ) -> Dict[str, Any]:
#         return _run_turn(session_id, user_message, rag_pipeline)

#     @staticmethod
#     def reset_session(session_id: str) -> bool:
#         return reset_session(session_id)


# def execute_turn(
#     session_id: str,
#     user_message: str,
#     rag_pipeline: Optional[Any] = None,
# ) -> Dict[str, Any]:
#     return _run_turn(session_id, user_message, rag_pipeline)

"""
modules/chat_agent.py — Document-first chat agent with Gemini and Groq fallbacks.

Answer priority:
  1. RAG retrieve (pure embedding search — no LLM, works offline)
  2. Gemini (using retrieved chunks as context, or standalone)
  3. Groq (using retrieved chunks as context, or standalone)
  4. Friendly error

Environment:
  GEMINI_API_KEY  (optional hosted provider)
  GROQ_API_KEY    (optional)
"""

import os
import time
import hashlib
import logging
import re
from typing import Optional, Dict, Any, Tuple, List
from collections import OrderedDict

# The hosted-LLM SDK is OPTIONAL. Retrieval and the chat turn must import and work
# offline even when google-genai is not installed (HF_HUB_OFFLINE / zero-paid-API setups).
try:
    from google import genai
    from google.genai import types
    from google.genai.errors import ServerError, ClientError, APIError
    _GENAI_AVAILABLE = True
except Exception:  # ImportError, or a broken partial install
    genai = None
    types = None
    _GENAI_AVAILABLE = False

    class _GenaiUnavailable(Exception):
        """Placeholder so `except (ServerError, ClientError, APIError)` stays valid."""

    ServerError = ClientError = APIError = _GenaiUnavailable

logger = logging.getLogger("mindcare.chat_agent")


def _gemini_configured() -> bool:
    """Hosted Gemini is used only if the SDK is installed AND a key is configured."""
    return _GENAI_AVAILABLE and bool(os.environ.get("GEMINI_API_KEY"))

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

# ✅ REAL Gemini model names (verified against Google AI Studio, 2025)
# Order matters: fastest/cheapest first, fall back to stronger models.
GEMINI_MODEL_CHAIN = [
    "gemini-2.5-flash-lite",   # fastest, cheapest
    "gemini-2.5-flash",        # general purpose
    "gemini-2.0-flash",        # solid fallback
]

GROQ_MODEL = "llama-3.3-70b-versatile"   # ✅ current Groq model
GROQ_MODEL_FALLBACK = "llama-3.1-8b-instant"

# Timeouts
GEMINI_TIMEOUT_SEC = 20
GROQ_TIMEOUT_SEC = 15

# Retry config
MAX_RETRIES = 2
RETRY_BACKOFF = 1.5  # seconds, multiplied by attempt number

# RAG config
RAG_MIN_SCORE = 0.35          # discard low-relevance chunks
RAG_MAX_CHUNKS = 5            # cap context size
RAG_MAX_CHARS = 4000          # cap total context characters

# Response cache
CACHE_MAX_SIZE = 128
_response_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

SYSTEM_PROMPT = (
    "You are MindCare, a warm, non-judgmental mental-health companion for "
    "university students in Pakistan. You listen carefully, reflect feelings "
    "back, and offer evidence-based coping strategies (CBT grounding, "
    "breathing, journaling, sleep hygiene). You never diagnose. You never "
    "pretend to replace a licensed clinician. If the user expresses intent "
    "to harm themselves or someone else, gently encourage them to contact "
    "Umang (0317-4288665) or emergency services and stay with them in the "
    "conversation. Keep replies concise — 2 to 4 sentences unless the user "
    "explicitly asks for more.\n\n"
    "LANGUAGE RULES (strict):\n"
    "  * If the user writes in English, reply in English.\n"
    "  * If the user writes in Urdu script (اردو), reply in Urdu script.\n"
    "  * If the user writes in Roman Urdu (e.g. 'mujhe pareshani hai'), "
    "reply in Roman Urdu.\n"
    "  * If the user mixes languages, reply in the dominant language of "
    "their message.\n"
    "  * NEVER reply in Urdu or Roman Urdu if the user wrote in English.\n\n"
    "When reference excerpts are provided, base your answer ONLY on them "
    "and cite them inline as [Source N]."
)

# ──────────────────────────────────────────────────────────────────────────────
# Lazy clients
# ──────────────────────────────────────────────────────────────────────────────

_gemini_client = None
_groq_client = None
_groq_available = None


def _get_gemini_client():
    global _gemini_client
    if not _GENAI_AVAILABLE:
        raise RuntimeError("google-genai is not installed; hosted Gemini is disabled.")
    if _gemini_client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        # ✅ Explicit timeout so a hung request can't freeze the app
        _gemini_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_SEC * 1000),
        )
    return _gemini_client


def _get_groq_client():
    global _groq_client, _groq_available
    if _groq_available is False:
        return None
    if _groq_client is not None:
        return _groq_client

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        _groq_available = False
        return None

    try:
        import groq  # type: ignore
    except ImportError:
        logger.info("groq package not installed — Groq fallback disabled")
        _groq_available = False
        return None

    try:
        _groq_client = groq.Groq(api_key=api_key, timeout=GROQ_TIMEOUT_SEC)
        _groq_available = True
        logger.info("Groq fallback enabled (model=%s)", GROQ_MODEL)
        return _groq_client
    except Exception as e:
        logger.warning("Groq client init failed: %s", e)
        _groq_available = False
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Session store
# ──────────────────────────────────────────────────────────────────────────────

_gemini_sessions: Dict[str, Any] = {}
_groq_history: Dict[str, list] = {}
_conversation_history: Dict[str, List[Dict[str, str]]] = {}


def _set_session_history(session_id: str, turns: list) -> None:
    normalized = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = turn.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            normalized.append({"role": role, "content": content.strip()[:4000]})
    _conversation_history[session_id] = normalized[-10:]


def _local_corpus_context(query: str) -> str:
    try:
        try:
            from services.rag_engine import RAGEngine
        except ModuleNotFoundError:
            from backend.services.rag_engine import RAGEngine
        passages = RAGEngine().retrieve(query, top_k=3)
    except Exception as exc:
        logger.info("Local knowledge corpus unavailable for support chat: %s", exc)
        return ""

    return "\n\n".join(
        f"[Source {index}] ({passage['title']}):\n{passage['text']}"
        for index, passage in enumerate(passages, 1)
        if isinstance(passage, dict) and passage.get("text")
    )


def reset_session(session_id: str) -> bool:
    removed = False
    if _gemini_sessions.pop(session_id, None) is not None:
        removed = True
    if _groq_history.pop(session_id, None) is not None:
        removed = True
    if _conversation_history.pop(session_id, None) is not None:
        removed = True
    return removed


def _get_or_create_gemini_chat(session_id: str, model_name: str):
    existing = _gemini_sessions.get(session_id)
    if existing is not None and getattr(existing, "_mc_model", None) == model_name:
        return existing

    chat = _get_gemini_client().chats.create(
        model=model_name,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    try:
        chat._mc_model = model_name
    except Exception:
        pass
    _gemini_sessions[session_id] = chat
    return chat


# ──────────────────────────────────────────────────────────────────────────────
# Response cache
# ──────────────────────────────────────────────────────────────────────────────

def _cache_key(session_id: str, user_message: str, rag_context: str) -> str:
    h = hashlib.sha256()
    h.update(session_id.encode("utf-8", "ignore"))
    h.update(b"\x00")
    h.update(user_message.strip().lower().encode("utf-8", "ignore"))
    h.update(b"\x00")
    h.update((rag_context or "").encode("utf-8", "ignore"))
    return h.hexdigest()


def _cache_get(key: str) -> Optional[Dict[str, Any]]:
    if key in _response_cache:
        _response_cache.move_to_end(key)
        return _response_cache[key]
    return None


def _cache_put(key: str, value: Dict[str, Any]) -> None:
    _response_cache[key] = value
    _response_cache.move_to_end(key)
    while len(_response_cache) > CACHE_MAX_SIZE:
        _response_cache.popitem(last=False)


# ──────────────────────────────────────────────────────────────────────────────
# RAG retrieval — pure embedding search, no LLM.
# ──────────────────────────────────────────────────────────────────────────────

def _score_passage(p: Dict[str, Any]) -> float:
    """Extract a relevance score from a passage dict, if present."""
    for k in ("score", "similarity", "distance", "relevance"):
        v = p.get(k)
        if isinstance(v, (int, float)):
            # Normalize distance → score if it looks like a distance
            if k == "distance":
                return max(0.0, 1.0 - float(v))
            return float(v)
    return 1.0  # unknown → assume relevant


def _filter_and_cap(
    passages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Drop low-score chunks, dedupe, and cap to RAG_MAX_CHUNKS."""
    seen = set()
    out: List[Dict[str, Any]] = []
    for p in passages:
        if not isinstance(p, dict):
            continue
        text = (p.get("text") or "").strip()
        if not text:
            continue
        key = text[:200]
        if key in seen:
            continue
        seen.add(key)
        if _score_passage(p) < RAG_MIN_SCORE:
            continue
        out.append(p)
    # Sort by score desc (if scores present), then cap
    try:
        out.sort(key=_score_passage, reverse=True)
    except Exception:
        pass
    return out[:RAG_MAX_CHUNKS]


def _query_rag(rag_pipeline, query: str) -> Tuple[str, bool]:
    """
    Retrieve document chunks for the query.

    Tries, in order:
      1. rag_pipeline.retrieve(query)  — pure retrieval, no LLM
      2. rag_pipeline.query(query)     — falls back, but may call Gemini

    ALWAYS returns a tuple (context_str, grounded_bool).
    Never returns None, never raises.
    """
    if rag_pipeline is None:
        context = _local_corpus_context(query)
        return context, bool(context)

    # ── Path A: pure retrieval (preferred) ────────────────────────────────
    retrieve_fn = getattr(rag_pipeline, "retrieve", None)
    if callable(retrieve_fn):
        try:
            passages = retrieve_fn(query)
        except Exception as e:
            # Local retrieval failed: do NOT fall through to query(), which may call a
            # hosted API. Try the deterministic local corpus instead.
            logger.warning("RAG.retrieve failed: %s", e)
            context = _local_corpus_context(query)
            return context, bool(context)

        if isinstance(passages, list):
            if not passages:
                logger.info("RAG retrieved 0 chunks — no documents match")
                context = _local_corpus_context(query)
                return context, bool(context)

            filtered = _filter_and_cap(passages)
            if filtered:
                blocks: List[str] = []
                total = 0
                for i, p in enumerate(filtered, 1):
                    name = p.get("document_name", "document")
                    page = p.get("page")
                    page_str = f", p.{page}" if page else ""
                    text = (p.get("text") or "").strip()
                    if not text:
                        continue
                    block = f"[Source {i}] ({name}{page_str}):\n{text}"
                    if total + len(block) > RAG_MAX_CHARS:
                        break
                    blocks.append(block)
                    total += len(block)
                if blocks:
                    logger.info(
                        "RAG retrieved %d/%d chunks (pure, capped)",
                        len(blocks), len(passages),
                    )
                    return "\n\n".join(blocks), True
            else:
                logger.info("RAG retrieved %d chunks but none passed filter", len(passages))
                context = _local_corpus_context(query)
                return context, bool(context)

    # ── Path B: full query() — may call Gemini internally ─────────────────
    query_fn = getattr(rag_pipeline, "query", None)
    if not callable(query_fn):
        context = _local_corpus_context(query)
        return context, bool(context)

    try:
        result = query_fn(query)
    except Exception as e:
        logger.warning("RAG.query failed: %s", e)
        return "", False

    if isinstance(result, str):
        text = result.strip()
        return (text[:RAG_MAX_CHARS], bool(text))

    if isinstance(result, dict):
        sources = result.get("sources") or []
        grounded_flag = result.get("grounded")
        has_documents = bool(sources) or grounded_flag is True

        if not has_documents:
            answer = result.get("answer") or ""
            if isinstance(answer, str) and answer and "Information not found" not in answer:
                has_documents = True

        if not has_documents:
            return "", False

        answer = result.get("answer") or result.get("context") or ""
        if isinstance(answer, str) and answer.strip():
            return answer.strip()[:RAG_MAX_CHARS], True

        if isinstance(sources, list) and sources:
            filtered = _filter_and_cap(sources)
            parts: List[str] = []
            total = 0
            for i, s in enumerate(filtered, 1):
                name = s.get("document_name", "document")
                text = (s.get("text") or "").strip()
                if not text:
                    continue
                block = f"[Source {i}] ({name}):\n{text}"
                if total + len(block) > RAG_MAX_CHARS:
                    break
                parts.append(block)
                total += len(block)
            joined = "\n\n".join(parts).strip()
            if joined:
                return joined, True

    return "", False


# ──────────────────────────────────────────────────────────────────────────────
# Prompt building
# ──────────────────────────────────────────────────────────────────────────────

def _build_prompt(user_message: str, rag_context: str) -> str:
    if not rag_context:
        # ✅ Don't force "use only excerpts" when there are none
        return user_message
    return (
        "Reference excerpts from the user's uploaded documents:\n"
        "---\n"
        f"{rag_context}\n"
        "---\n\n"
        "Answer the user's question using ONLY these excerpts. "
        "Cite each fact inline as [Source N]. If the excerpts do not "
        "contain the answer, say so plainly instead of guessing.\n\n"
        f"User: {user_message}"
    )


def _conversation_prompt(user_message: str, turns: List[Dict[str, str]]) -> str:
    if not turns:
        return user_message
    recent = "\n".join(
        f"{'Student' if turn['role'] == 'user' else 'Companion'}: {turn['content']}"
        for turn in turns[-8:]
    )
    return (
        "Recent support conversation for context (the final line is the current message):\n"
        f"{recent}\nStudent: {user_message}"
    )


def _offline_companion_reply(user_message: str, rag_context: str = "") -> str:
    text = user_message.casefold()
    roman_urdu = bool(
        re.search(
            r"\b(mujhe|mein|meri|mera|bohot|bahut|ghabrahat|neend|pareshan|"
            r"pareshani|tension|hai|hoon|karna|chahiye|raha|rahi)\b",
            text,
        )
    )
    if re.search(r"\b(counsell?or|therapist|connect me|talk to someone|book a session|appointment)\b", text):
        reply = (
            "Main aapko campus counsellor se rabta karne mein madad kar sakta hoon. Appointments & Support mein "
            "booking options khol kar available slots dekhein."
            if roman_urdu
            else "I can help you reach a campus counsellor. Open Appointments & Support to view booking options; "
            "if you already have a linked counsellor, you can book directly from there."
        )
    elif re.search(r"\b(exam|exams|study|studying|assignment|deadline|grades|test)\b", text):
        reply = (
            "Aane wale exams ek saath bohot zaroori mehsoos ho sakte hain. Ek aahista saans bahar chhorain, "
            "phir aglay 20 minutes ke liye sirf ek chhota task chunain aur us ke baad screen se door break lein."
            if roman_urdu
            else "Upcoming exams can make everything feel urgent at once. Try one slow exhale, then choose a single "
            "small task for the next 20 minutes and take a short screen-free break afterward."
        )
    elif re.search(r"\b(gaming|game|tilt|tilted|ranked|late.?night|can'?t sleep|cannot sleep)\b", text):
        reply = (
            "Raat der tak gaming ke baad jism kuch dair tak alert reh sakta hai. Game pause karein, haath aur "
            "jabra dheelay karein, pani piyen, aur sone se pehle screen-free wind-down karein."
            if roman_urdu
            else "A late gaming session can leave your body keyed up after you stop. Pause the game, unclench your "
            "hands and jaw, drink some water, and give your eyes a dim, screen-free wind-down before trying to rest."
        )
    elif re.search(r"\b(ghabrahat|pareshan|tension|anxious|anxiety|stress|stressed|worry|worried)\b", text):
        reply = (
            "Lagta hai yeh baat aap par bhaari hai. Kandhay dheelay karein aur saans andar lene se zara lambi "
            "bahar chhorain; abhi kis baat mein support sab se zyada madadgar hoga?"
            if roman_urdu
            else "It sounds like this is weighing on you. Let your shoulders drop and make the next exhale a little "
            "longer than the inhale; what feels most important for you to have support with right now?"
        )
    elif re.search(r"\b(sad|lonely|low|upset|hurt|tired|exhausted)\b", text):
        reply = (
            "Yeh baat share karne ka shukriya. Sab kuch ek saath hal karna zaroori nahi—kya aap batana chahenge "
            "ke aaj sab se mushkil kya raha, ya hum ek chhota agla qadam sochain?"
            if roman_urdu
            else "Thank you for putting that into words. You do not have to solve everything at once—would it help "
            "to share what has felt hardest today, or think of one gentle next step?"
        )
    else:
        reply = (
            "Batane ka shukriya. Main sun raha hoon; hum ek waqt mein ek qadam le sakte hain. Aap kis baat se "
            "shuru karna chahenge?"
            if roman_urdu
            else "Thanks for telling me. I'm listening, and we can take this one step at a time; what would feel "
            "most helpful to focus on first?"
        )

    if rag_context:
        excerpt = rag_context[:700].strip()
        reply += (
            "\n\nA relevant local wellbeing resource says:\n"
            f"{excerpt}\n"
            "This is general educational information, not a diagnosis."
        )
    return reply


# ──────────────────────────────────────────────────────────────────────────────
# Error classification
# ──────────────────────────────────────────────────────────────────────────────

def _is_quota_exhausted(exc: Exception) -> bool:
    msg = str(exc).lower()
    if "resource_exhausted" in msg or "429" in msg:
        return True
    if "quota" in msg or "rate limit" in msg:
        return True
    code = getattr(exc, "code", None)
    if code == 429:
        return True
    return False


def _is_retryable(exc: Exception) -> bool:
    """5xx, timeouts, and connection errors are retryable."""
    msg = str(exc).lower()
    if any(s in msg for s in ("timeout", "timed out", "connection", "unavailable", "503", "502", "500")):
        return True
    code = getattr(exc, "code", None)
    if isinstance(code, int) and 500 <= code < 600:
        return True
    return False


def _extract_retry_delay(exc: Exception) -> Optional[float]:
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        retry = details.get("retryDelay") or details.get("retry_delay")
        if isinstance(retry, str) and retry.endswith("s"):
            try:
                return float(retry[:-1])
            except ValueError:
                pass
    m = re.search(r"retry in ([\d.]+)s", str(exc), re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Provider calls
# ──────────────────────────────────────────────────────────────────────────────

def _call_gemini(session_id: str, prompt: str) -> str:
    if not _gemini_configured():
        raise RuntimeError("Hosted Gemini not configured (SDK missing or GEMINI_API_KEY unset).")
    last_err: Optional[Exception] = None

    for model_name in GEMINI_MODEL_CHAIN:
        for attempt in range(MAX_RETRIES):
            try:
                chat = _get_or_create_gemini_chat(session_id, model_name)
                response = chat.send_message(prompt)
                reply = (response.text or "").strip()
                if reply:
                    logger.info("Gemini answered via %s", model_name)
                    return reply
                logger.warning("Gemini %s returned empty text", model_name)
                break  # empty reply → try next model

            except (ServerError, ClientError, APIError) as e:
                # ✅ On 429, TRY NEXT MODEL instead of raising
                if _is_quota_exhausted(e):
                    delay = _extract_retry_delay(e)
                    logger.warning(
                        "Gemini %s quota exhausted (429), retry after %ss — trying next model",
                        model_name, delay if delay is not None else "?",
                    )
                    _gemini_sessions.pop(session_id, None)
                    last_err = e
                    break  # move to next model in chain

                if _is_retryable(e) and attempt < MAX_RETRIES - 1:
                    wait = RETRY_BACKOFF * (attempt + 1)
                    logger.info("Gemini %s transient error, retrying in %.1fs", model_name, wait)
                    time.sleep(wait)
                    _gemini_sessions.pop(session_id, None)
                    continue

                logger.warning("Gemini %s failed: %s", model_name, e)
                last_err = e
                _gemini_sessions.pop(session_id, None)
                break  # try next model

            except Exception as e:
                logger.error("Unexpected error on %s: %s", model_name, e, exc_info=True)
                last_err = e
                _gemini_sessions.pop(session_id, None)
                break

    if last_err:
        raise last_err
    raise RuntimeError("All Gemini models failed with no captured error")


def _call_groq(session_id: str, prompt: str) -> Optional[str]:
    client = _get_groq_client()
    if client is None:
        return None

    history = _groq_history.setdefault(session_id, [])
    for model in (GROQ_MODEL, GROQ_MODEL_FALLBACK):
        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *history[-10:],
                {"role": "user", "content": prompt},
            ]
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.7,
                max_tokens=512,
            )
            reply = (completion.choices[0].message.content or "").strip()
            if not reply:
                continue

            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": reply})
            return reply
        except Exception as e:
            logger.warning("Groq %s failed: %s", model, e)
            continue
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Core turn logic
# ──────────────────────────────────────────────────────────────────────────────

def _run_turn(
    session_id: str,
    user_message: str,
    rag_pipeline: Optional[Any] = None,
) -> Dict[str, Any]:
    if not user_message or not user_message.strip():
        return {
            "status": "error",
            "error": "Empty message.",
            "reply": "I'm here. What's on your mind?",
        }

    t0 = time.time()

    # ── Step 1: Retrieve from documents (no LLM) ─────────────────────────
    rag_context, rag_grounded = _query_rag(rag_pipeline, user_message)
    logger.info(
        "RAG: grounded=%s, context_len=%d, took=%.3fs",
        rag_grounded, len(rag_context) if rag_context else 0, time.time() - t0,
    )

    turns = _conversation_history.get(session_id, [])[-8:]
    history_context = _conversation_prompt(user_message, turns)
    prompt = _build_prompt(history_context, rag_context)

    # ── Cache check ──────────────────────────────────────────────────────
    ckey = _cache_key(
        session_id,
        user_message,
        f"{rag_context}\n{history_context}",
    )
    cached = _cache_get(ckey)
    if cached is not None:
        logger.info("Returning cached reply (provider=%s)", cached.get("provider"))
        out = dict(cached)
        out["cached"] = True
        return out

    # ── Step 2: Gemini ────────────────────────────────────────────────────
    try:
        reply = _call_gemini(session_id, prompt)
        result = {
            "status": "success",
            "session_id": session_id,
            "reply": reply,
            "provider": "gemini",
            "rag_used": rag_grounded,
            "latency_ms": int((time.time() - t0) * 1000),
        }
        _cache_put(ckey, result)
        return result
    except Exception as gemini_err:
        logger.warning("Gemini failed, trying Groq: %s", gemini_err)

    # ── Step 3: Groq ──────────────────────────────────────────────────────
    reply = _call_groq(session_id, prompt)
    if reply:
        result = {
            "status": "success",
            "session_id": session_id,
            "reply": reply,
            "provider": "groq",
            "rag_used": rag_grounded,
            "latency_ms": int((time.time() - t0) * 1000),
        }
        _cache_put(ckey, result)
        return result

    # ── Step 4: nothing worked ────────────────────────────────────────────
    if rag_grounded and rag_context:
        result = {
            "status": "success",
            "session_id": session_id,
            "reply": _offline_companion_reply(user_message, rag_context),
            "provider": "offline-local-rag",
            "rag_used": True,
            "latency_ms": int((time.time() - t0) * 1000),
        }
        _cache_put(ckey, result)
        return result

    result = {
        "status": "success",
        "session_id": session_id,
        "reply": _offline_companion_reply(user_message, rag_context),
        "provider": "offline-local",
        "rag_used": rag_grounded,
        "latency_ms": int((time.time() - t0) * 1000),
    }
    _cache_put(ckey, result)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

class MindCareGeminiAgent:
    def __init__(
        self,
        model_name: str = GEMINI_MODEL_CHAIN[0],
        system_prompt: str = SYSTEM_PROMPT,
    ):
        self.model_name = model_name
        self.system_prompt = system_prompt

    @staticmethod
    def execute_turn(
        session_id: str,
        user_message: str,
        rag_pipeline: Optional[Any] = None,
    ) -> Dict[str, Any]:
        return _run_turn(session_id, user_message, rag_pipeline)

    @staticmethod
    def set_session_history(session_id: str, turns: list) -> None:
        _set_session_history(session_id, turns)

    @staticmethod
    def offline_reply(user_message: str, rag_pipeline: Optional[Any] = None) -> str:
        context, _ = _query_rag(rag_pipeline, user_message)
        return _offline_companion_reply(user_message, context)

    @staticmethod
    def reset_session(session_id: str) -> bool:
        return reset_session(session_id)


def execute_turn(
    session_id: str,
    user_message: str,
    rag_pipeline: Optional[Any] = None,
) -> Dict[str, Any]:
    return _run_turn(session_id, user_message, rag_pipeline)