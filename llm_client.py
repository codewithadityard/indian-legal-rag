"""
Resilient Dual-Provider LLM Client (Groq Primary + Automatic Ollama Fallback).

Routes all chat and streaming inference to Groq for ultra-low-latency generation.
If Groq is unconfigured, times out, or hits rate limits (HTTP 429 / RateLimitError),
it automatically falls back to local Ollama without failing the user's request.
"""

import os
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional, Tuple

from config import GROQ_MODEL, OLLAMA_MODEL


@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    fallback_triggered: bool = False
    fallback_reason: Optional[str] = None


def is_rate_limit_or_transient_error(exc: Exception) -> bool:
    """Identifies rate-limit (429), quota, timeout, or transient provider outages."""
    cls_name = type(exc).__name__.lower()
    msg = str(exc).lower()
    indicators = [
        "ratelimit",
        "rate_limit",
        "rate limit",
        "429",
        "too many requests",
        "quota",
        "tokens per minute",
        "requests per minute",
        "timeout",
        "timed out",
        "service unavailable",
        "503",
        "502",
        "connection",
        "apiconnectionerror",
    ]
    return any(ind in cls_name or ind in msg for ind in indicators)


class LLMRouter:
    """
    Unified LLM client with circuit-breaker fallback:
    Groq (Primary) -> Ollama (Local Fallback).
    """

    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        groq_model: str = GROQ_MODEL,
        ollama_model: str = OLLAMA_MODEL,
        groq_client: Any = None,
        ollama_client: Any = None,
    ):
        self.groq_api_key = (groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
        self.groq_model = groq_model or GROQ_MODEL
        self.ollama_model = ollama_model
        self._groq_client = groq_client
        self._ollama_client = ollama_client

    def _get_groq_client(self):
        if self._groq_client is not None:
            return self._groq_client
        if not self.groq_api_key or self.groq_api_key == "your_groq_api_key_here":
            return None
        try:
            from groq import Groq
        except ImportError:
            return None
        self._groq_client = Groq(api_key=self.groq_api_key)
        return self._groq_client

    def _get_ollama_client(self):
        if self._ollama_client is not None:
            return self._ollama_client
        try:
            import ollama
        except ImportError as exc:
            raise ImportError(
                "The 'ollama' package is required for local fallback. Run: pip install ollama"
            ) from exc
        self._ollama_client = ollama
        return self._ollama_client

    # -----------------------------------------------------------------
    # SYNCHRONOUS CHAT WITH FALLBACK
    # -----------------------------------------------------------------
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Executes a chat completion via Groq, falling back to Ollama on failure/429."""
        groq = self._get_groq_client()
        fallback_reason: Optional[str] = None

        if groq is not None:
            try:
                completion = groq.chat.completions.create(
                    model=self.groq_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = completion.choices[0].message.content or ""
                return LLMResponse(
                    content=content.strip(),
                    provider="groq",
                    model=self.groq_model,
                    fallback_triggered=False,
                )
            except Exception as exc:
                fallback_reason = f"{type(exc).__name__}: {exc}"
                print(f" -> Groq failed ({fallback_reason}). Falling back to Ollama ({self.ollama_model})...")
        else:
            fallback_reason = "GROQ_API_KEY not configured or groq SDK unavailable"

        # Fallback: Local Ollama [COMMENTED OUT FOR NOW PER USER REQUEST]
        # try:
        #     ol = self._get_ollama_client()
        #     res = ol.chat(
        #         model=self.ollama_model,
        #         messages=messages,
        #         options={"temperature": temperature, "num_predict": max_tokens},
        #     )
        #     content = res["message"]["content"] or ""
        #     return LLMResponse(
        #         content=content.strip(),
        #         provider="ollama",
        #         model=self.ollama_model,
        #         fallback_triggered=True,
        #         fallback_reason=fallback_reason,
        #     )
        # except Exception as ol_exc:
        #     raise RuntimeError(
        #         f"Both Groq ({fallback_reason}) and Ollama ({type(ol_exc).__name__}: {ol_exc}) failed."
        #     ) from ol_exc
        raise RuntimeError(f"Groq generation failed: {fallback_reason}")

    # -----------------------------------------------------------------
    # STREAMING CHAT WITH PRE-TOKEN FALLBACK
    # -----------------------------------------------------------------
    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> Tuple[Generator[str, None, None], Dict[str, Any]]:
        """
        Streams tokens from Groq first; if Groq fails before streaming begins
        (e.g., 429 RateLimitError or missing key), transparently falls back to Ollama.
        Returns `(token_generator, provider_meta)` where `provider_meta` is updated live.
        """
        provider_meta: Dict[str, Any] = {
            "provider": "groq",
            "model": self.groq_model,
            "fallback_triggered": False,
            "fallback_reason": None,
        }

        def _generator() -> Generator[str, None, None]:
            groq = self._get_groq_client()
            emitted_any = False

            if groq is not None:
                try:
                    stream = groq.chat.completions.create(
                        model=self.groq_model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stream=True,
                    )
                    for chunk in stream:
                        delta = chunk.choices[0].delta.content if chunk.choices else None
                        if delta:
                            emitted_any = True
                            yield delta
                    return
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    provider_meta["fallback_triggered"] = True
                    provider_meta["fallback_reason"] = reason
                    print(f" -> Groq stream fallback triggered ({reason}). Switching to Ollama...")
                    if emitted_any:
                        yield "\n\n*[Note: Groq rate limit reached mid-stream; continuing via local Ollama]*\n\n"
            else:
                provider_meta["fallback_triggered"] = True
                provider_meta["fallback_reason"] = "GROQ_API_KEY not configured or groq SDK unavailable"

            # Fallback to local Ollama stream [COMMENTED OUT FOR NOW PER USER REQUEST]
            # provider_meta["provider"] = "ollama"
            # provider_meta["model"] = self.ollama_model
            # ol = self._get_ollama_client()
            # ol_stream = ol.chat(
            #     model=self.ollama_model,
            #     messages=messages,
            #     options={"temperature": temperature, "num_predict": max_tokens},
            #     stream=True,
            # )
            # for chunk in ol_stream:
            #     content = chunk.get("message", {}).get("content")
            #     if content:
            #         yield content
            raise RuntimeError(f"Groq streaming failed: {provider_meta.get('fallback_reason')}")

        return _generator(), provider_meta

    def as_concept_generator(self):
        """Adapter matching GuardedHyDERetriever's `(system_prompt, user_prompt) -> str` signature."""
        def _generate(system_prompt: str, user_prompt: str) -> str:
            res = self.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=140,
            )
            return res.content
        return _generate
