from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Optional

from app.config import Settings


class GeminiAgentBridge:
    """
    Official google-genai (>=3.5.0) client wrapper for the 6 trading agents.
    Uses Interactions API (v1) with structured JSON response_format and
    Decisions API (v1beta, gemini-decision-1) for calibrated risk checks.
    Falls back cleanly if GEMINI_API_KEY is unset or a call times out.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Any = None
        self._beta_client: Any = None
        self._last_call_by_role: dict[str, float] = {}
        self._min_interval_sec: float = 4.0
        self.last_error: str = ""
        self._init_clients()

    def _init_clients(self) -> None:
        api_key = (self.settings.gemini_api_key or "").strip()
        if not api_key:
            self._client = None
            self._beta_client = None
            return
        try:
            from google import genai

            self._client = genai.Client(api_key=api_key)
            self._beta_client = genai.Client(
                api_key=api_key,
                http_options={"api_version": "v1beta"},
            )
            self.last_error = ""
        except Exception as exc:
            self._client = None
            self._beta_client = None
            self.last_error = str(exc)

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def model_for_role(self, role: str) -> str:
        if role == "entry":
            return self.settings.gemini_model_strategic
        if role in ("hedge", "news"):
            return self.settings.gemini_model_balanced
        if role == "risk" and self.settings.gemini_use_decision_api:
            return "gemini-decision-1"
        return self.settings.gemini_model_fast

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
        json_schema: dict[str, Any],
        timeout_sec: float = 8.0,
    ) -> Optional[dict[str, Any]]:
        if not self.is_configured or not self._can_call(role):
            return None

        model = self.model_for_role(role)
        prompt = json.dumps(payload, separators=(",", ":"))

        def _invoke() -> Optional[dict[str, Any]]:
            interaction = self._client.interactions.create(
                model=model,
                system_instruction=system_instruction,
                input=prompt,
                store=False,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": json_schema,
                },
            )
            raw = interaction.output_text
            if not raw:
                return None
            return json.loads(raw)

        try:
            result = await asyncio.wait_for(asyncio.to_thread(_invoke), timeout=timeout_sec)
            self.last_error = ""
            return result
        except Exception as exc:
            self.last_error = f"{role}: {exc}"
            return None

    async def risk_veto_check(
        self,
        proposal_context: dict[str, Any],
        timeout_sec: float = 6.0,
    ) -> Optional[tuple[bool, float, str]]:
        """
        Uses Gemini Decisions API (gemini-decision-1) for fast calibrated approve/veto.
        Returns (approved, probability_approve, explanation) or None on fallback.
        """
        if not self._beta_client or not self.settings.gemini_use_decision_api:
            return None
        if not self._can_call("risk"):
            return None

        context_str = json.dumps(proposal_context, separators=(",", ":"))

        def _invoke() -> Optional[tuple[bool, float, str]]:
            res = self._beta_client.decisions.create(
                model="gemini-decision-1",
                input=context_str,
                questions={
                    "approve_trade": {
                        "type": "noul",
                        "instructions": (
                            "Should the risk desk approve this proposed paper trade given "
                            "its trend alignment, RSI extremity, reward-to-risk ratio, and portfolio exposure? "
                            "Answer yes only if risk-reward and regime alignment are reasonable."
                        ),
                    }
                },
            )
            ans = res.answers.get("approve_trade") if res and getattr(res, "answers", None) else None
            if ans is None:
                return None
            prob_yes = float(getattr(ans, "noul", 0.5))
            approved = prob_yes >= 0.45
            return approved, prob_yes, f"gemini-decision-1 P(approve)={prob_yes:.2f}"

        try:
            result = await asyncio.wait_for(asyncio.to_thread(_invoke), timeout=timeout_sec)
            self.last_error = ""
            return result
        except Exception as exc:
            self.last_error = f"risk-decision: {exc}"
            return None
