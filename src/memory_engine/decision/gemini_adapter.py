"""Gemini-powered JEV adapter with deterministic fallback."""

from __future__ import annotations

import json
import os
from typing import Any

from memory_engine.decision.jev import JEV, JEVAction, JEVDecision
from memory_engine.formation.candidate import CandidateMemory
from memory_engine.kernel.models import Memory, MemoryStatus


class GeminiJEVAdapter:
    """Use Google Gemini to evaluate memory candidates, with safe fallback."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        fallback: JEV | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("MEMORY_GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.fallback = fallback or JEV()

    def evaluate(
        self,
        candidate: CandidateMemory,
        existing_memories: tuple[Memory, ...],
    ) -> JEVDecision:
        """Evaluate a candidate using Gemini if configured, else deterministic JEV."""
        if not self.api_key:
            return self.fallback.evaluate(candidate, existing_memories)

        try:
            from google import genai

            client = genai.Client(api_key=self.api_key)
            active = [m for m in existing_memories if m.status == MemoryStatus.ACTIVE][:15]
            existing_payload = [
                {
                    "memory_id": str(m.memory_id),
                    "content": m.content,
                    "memory_type": m.memory_type.value,
                    "scope": m.scope,
                }
                for m in active
            ]

            prompt = (
                "You are JEV (Judgment, Evaluation, Validation) for a cognitive memory engine.\n"
                "Choose one action from: STORE, IGNORE, UPDATE, MERGE, SUPERSEDE, REINFORCE, "
                "CONFLICT, CREATE_RELATION, UNCERTAIN.\n"
                "Return strict JSON with keys: action, reason, matched_memory_id (string or null), "
                "confidence (0..1), requires_review (bool).\n\n"
                f"Candidate: {json.dumps({'content': candidate.content, 'type': candidate.memory_type.value, 'scope': candidate.scope})}\n"
                f"Existing active memories: {json.dumps(existing_payload)}"
            )

            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
            raw = (response.text or "").strip()
            if raw.startswith("```"):
                raw = raw.strip("`").removeprefix("json").strip()
            data: dict[str, Any] = json.loads(raw)

            action = JEVAction(str(data.get("action", "store")).strip().lower())
            matched_id = data.get("matched_memory_id")
            if matched_id is not None:
                matched_id = str(matched_id).strip() or None
            valid_ids = {str(m.memory_id) for m in active}
            if matched_id and matched_id not in valid_ids:
                matched_id = None

            targets = (matched_id,) if matched_id else ()
            return JEVDecision(
                action=action,
                reason=str(data.get("reason") or "Evaluated by Gemini JEV."),
                matched_memory_id=matched_id,
                target_memory_ids=targets,
                confidence=max(0.0, min(1.0, float(data.get("confidence", candidate.confidence)))),
                requires_review=bool(data.get("requires_review", False)),
                metadata={"provider": "gemini", "model": self.model},
            )
        except Exception:
            return self.fallback.evaluate(candidate, existing_memories)
