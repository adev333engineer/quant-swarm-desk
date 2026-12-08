from __future__ import annotations

import json
import time
from typing import Any, Literal, Optional

import httpx

from app.agents.gemini_client import GeminiAgentBridge
from app.config import Settings


EngineMode = Literal["local", "hybrid", "gemini", "nvidia", "deepseek"]


class OpenAICompatibleProvider:
    """Async REST client for OpenAI-compatible LLM APIs (NVIDIA NIM Build & DeepSeek API)."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        strategic_model: str,
        fast_model: str,
        min_interval_sec: float = 5.0,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or "").strip()
        self.strategic_model = strategic_model
        self.fast_model = fast_model
        self._min_interval_sec = min_interval_sec
        self._last_call_by_role: dict[str, float] = {}
        self.last_error: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def model_for_role(self, role: str) -> str:
        if role in ("entry", "hedge", "news"):
            return self.strategic_model
        return self.fast_model

    def _can_call(self, role: str) -> bool:
        now = time.monotonic()
        last = self._last_call_by_role.get(role, 0.0)
        if now - last < self._min_interval_sec:
            return False
        self._last_call_by_role[role] = now
        return True

    async def structured_decision(
        self,
        role: str,
        system_instruction: str,
        payload: dict[str, Any],
        timeout_sec: float = 12.0,
    ) -> Optional[dict[str, Any]]:
        if not self.is_configured or not self._can_call(role):
            return None

        model = self.model_for_role(role)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 700,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"{system_instruction} "
                        "Always reply with a single raw valid JSON object and nothing else."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(payload, separators=(",", ":")),
                },
            ],
        }
        if self.name == "deepseek":
            body["response_format"] = {"type": "json_object"}

        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
                if resp.status_code == 429:
                    self.last_error = f"{self.name} rate limit (429) — falling back to local"
                    return None
                resp.raise_for_status()
                data = resp.json()
                content = (data["choices"][0]["message"].get("content") or "").strip()
                if not content:
                    self.last_error = f"{self.name}/{role}: empty content"
                    return None
                # Strip markdown fences or surrounding text to extract the JSON object safely
                if content.startswith("```"):
                    lines = content.splitlines()
                    content = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
                start_idx = content.find("{")
                end_idx = content.rfind("}")
                if start_idx != -1 and end_idx > start_idx:
                    content = content[start_idx : end_idx + 1]
                parsed = json.loads(content)
                self.last_error = ""
                return parsed if isinstance(parsed, dict) else None
        except Exception as exc:
            self.last_error = f"{self.name}/{role}: {str(exc)[:80]}"
            return None


class MultiLLMRouter:
    """
    Unified AI filter router supporting:
      - local    : deterministic quantitative engine (no API key)
      - nvidia   : NVIDIA NIM Build free API (DeepSeek-V3 / Llama 3.3 via integrate.api.nvidia.com)
      - deepseek : DeepSeek API direct (deepseek-chat)
      - gemini   : Google Gemini official SDK (gemini-4-neon / hydrogen / decision-1)
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.gemini = GeminiAgentBridge(settings)
        self.nvidia = OpenAICompatibleProvider(
            name="nvidia",
            base_url=settings.nvidia_base_url,
            api_key=settings.nvidia_api_key,
            strategic_model=settings.nvidia_model_strategic,
            fast_model=settings.nvidia_model_fast,
            min_interval_sec=5.0,
        )
        self.deepseek = OpenAICompatibleProvider(
            name="deepseek",
            base_url=settings.deepseek_base_url,
            api_key=settings.deepseek_api_key,
            strategic_model=settings.deepseek_model_strategic,
            fast_model=settings.deepseek_model_fast,
            min_interval_sec=4.0,
        )

    def configured_providers(self) -> dict[str, bool]:
        return {
            "local": True,
            "hybrid": self.deepseek.is_configured or self.nvidia.is_configured,
            "gemini": self.gemini.is_configured,
            "nvidia": self.nvidia.is_configured,
            "deepseek": self.deepseek.is_configured,
        }

    def is_mode_ready(self, mode: EngineMode) -> bool:
        return self.configured_providers().get(mode, False)

    def model_for_role(self, mode: EngineMode, role: str) -> str:
        if mode == "hybrid":
            if role == "entry" and self.deepseek.is_configured:
                return f"deepseek:{self.deepseek.strategic_model}"
            if role == "news" and self.nvidia.is_configured:
                return f"nvidia:{self.nvidia.fast_model.split('/')[-1]}"
            return "local-quant"
        if mode == "gemini" and self.gemini.is_configured:
            return self.gemini.model_for_role(role)
        if mode == "nvidia" and self.nvidia.is_configured:
            return self.nvidia.model_for_role(role)
        if mode == "deepseek" and self.deepseek.is_configured:
            return self.deepseek.model_for_role(role)
        return "local-quant"

    def last_error(self, mode: EngineMode) -> str:
        if mode == "hybrid":
            return self.deepseek.last_error or self.nvidia.last_error
        if mode == "gemini":
            return self.gemini.last_error
        if mode == "nvidia":
            return self.nvidia.last_error
        if mode == "deepseek":
            return self.deepseek.last_error
        return ""

    async def structured_decision(
        self,
        mode: EngineMode,
        role: str,
        system_instruction: str,
        payload: dict[str, Any],
        json_schema: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        if mode == "local":
            return None
        if mode == "hybrid":
            # Winning hybrid routing: DeepSeek filters breakout entries; NVIDIA Bolt classifies news;
            # exit & risk stay pure deterministic Python (0 ms, zero over-veto).
            if role == "entry" and self.deepseek.is_configured:
                return await self.deepseek.structured_decision(role, system_instruction, payload)
            if role == "news" and self.nvidia.is_configured:
                return await self.nvidia.structured_decision(role, system_instruction, payload)
            return None
        if mode == "gemini":
            return await self.gemini.structured_decision(role, system_instruction, payload, json_schema)
        if mode == "nvidia":
            return await self.nvidia.structured_decision(role, system_instruction, payload)
        if mode == "deepseek":
            return await self.deepseek.structured_decision(role, system_instruction, payload)
        return None

    async def classify_news_headlines(
        self,
        mode: EngineMode,
        headlines: list[str],
    ) -> Optional[dict[str, Any]]:
        """Uses NVIDIA Bolt (in hybrid/nvidia mode) or DeepSeek/Gemini to judge real macro/crypto headlines."""
        if not headlines or mode == "local":
            return None
        system = (
            "You are the News Risk Officer on a crypto trading desk (BTC, ETH, SOL, DOGE, ADA, XRP). "
            "Review the latest headlines and decide if there is an IMMEDIATE major market shock "
            "(e.g. surprise Fed/FOMC rate shock, major exchange hack/insolvency, SEC enforcement shock, war/tariff crash). "
            "Normal daily price articles or routine news are NOT high impact. "
            "Reply ONLY with JSON: {\"pause_trading\": true|false, \"impact\": \"LOW\"|\"MEDIUM\"|\"HIGH\", \"reason\": \"max 12 words\"}."
        )
        return await self.structured_decision(
            mode=mode,
            role="news",
            system_instruction=system,
            payload={"headlines": headlines[:8]},
            json_schema={
                "type": "object",
                "properties": {
                    "pause_trading": {"type": "boolean"},
                    "impact": {"type": "string", "enum": ["LOW", "MEDIUM", "HIGH"]},
                    "reason": {"type": "string"},
                },
                "required": ["pause_trading", "impact", "reason"],
            },
        )

    async def risk_veto_check(
        self,
        mode: EngineMode,
        proposal_context: dict[str, Any],
    ) -> Optional[tuple[bool, float, str]]:
        # In hybrid mode, risk veto is strictly deterministic RiskGuard (proven superior in A/B test)
        if mode in ("local", "hybrid"):
            return None
        if mode == "gemini":
            return await self.gemini.risk_veto_check(proposal_context)
        if mode in ("nvidia", "deepseek"):
            provider = self.nvidia if mode == "nvidia" else self.deepseek
            res = await provider.structured_decision(
                role="risk",
                system_instruction=(
                    "You are the Risk Officer on a disciplined trading desk. "
                    "Return JSON {\"approve\": true|false, \"confidence\": 0.0-1.0, \"reason\": \"short\"}. "
                    "Approve only if trend (EMA200), ADX regime strength, and risk-reward are sound."
                ),
                payload=proposal_context,
            )
            if res is None or "approve" not in res:
                return None
            approved = bool(res.get("approve", True))
            conf = float(res.get("confidence", 0.5))
            reason = str(res.get("reason", f"{mode} risk check"))[:65]
            return approved, conf, f"{mode}: {reason}"
        return None
