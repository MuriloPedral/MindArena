from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Callable


DecisionPayload = dict[str, object]
ResponseGenerator = Callable[[str], str]


@dataclass
class NegotiationAgent:
    name: str
    personality_key: str
    personality_description: str
    objective: str
    memory_limit: int = 5
    memory: deque[str] = field(init=False)

    def __post_init__(self) -> None:
        self.memory = deque(maxlen=self.memory_limit)

    def remember(self, event: str) -> None:
        self.memory.append(event)

    def memory_snapshot(self) -> list[str]:
        return list(self.memory)

    def decide(
        self,
        prompt_template: str,
        state: dict[str, object],
        response_generator: ResponseGenerator,
    ) -> DecisionPayload:
        prompt = self._build_prompt(prompt_template, state)
        raw_response = response_generator(prompt)
        decision = self._parse_response(raw_response)
        decision["raw_response"] = raw_response
        return decision

    def _build_prompt(self, prompt_template: str, state: dict[str, object]) -> str:
        machine_state = {
            "agent": {
                "name": self.name,
                "personality_key": self.personality_key,
                "personality_description": self.personality_description,
                "objective": self.objective,
                "memory": self.memory_snapshot(),
            },
            "negotiation": state,
        }
        return prompt_template.format(
            name=self.name,
            personality_key=self.personality_key,
            personality_description=self.personality_description,
            objective=self.objective,
            memory=json.dumps(self.memory_snapshot(), ensure_ascii=False, indent=2),
            state_json=json.dumps(machine_state, ensure_ascii=False, indent=2),
        )

    def _parse_response(self, raw_response: str) -> DecisionPayload:
        fallback = {
            "decision": "reject",
            "message": "Nao consegui estruturar uma resposta confiavel.",
            "reasoning": "Fallback defensivo do parser.",
            "proposal": None,
        }
        if not raw_response:
            return fallback

        cleaned = raw_response.strip()
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not match:
                return fallback
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                return fallback

        decision = str(payload.get("decision", "reject")).strip().lower()
        if decision not in {"propose", "accept", "reject", "counter"}:
            decision = "reject"

        proposal = payload.get("proposal")
        if not isinstance(proposal, dict):
            proposal = None
        else:
            normalized_proposal: dict[str, int] = {}
            for name, amount in proposal.items():
                try:
                    normalized_proposal[str(name)] = int(amount)
                except (TypeError, ValueError):
                    normalized_proposal = {}
                    break
            proposal = normalized_proposal or None

        return {
            "decision": decision,
            "message": str(payload.get("message", "")).strip()
            or "Sem comentario adicional.",
            "reasoning": str(payload.get("reasoning", "")).strip()
            or "Sem justificativa fornecida.",
            "proposal": proposal,
        }
