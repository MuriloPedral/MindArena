from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass


@dataclass
class LLMResponder:
    provider: str = "mock"
    model: str = "gpt-4.1-mini"
    seed: int = 42

    def generate_response(self, prompt: str) -> str:
        if self.provider == "openai":
            try:
                return self._generate_openai_response(prompt)
            except Exception as exc:
                fallback = self._generate_mock_response(prompt)
                fallback_payload = json.loads(fallback)
                fallback_payload["reasoning"] += f" | Fallback para mock por erro no provider OpenAI: {exc}"
                return json.dumps(fallback_payload, ensure_ascii=False)
        return self._generate_mock_response(prompt)

    def _generate_openai_response(self, prompt: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY nao configurada.")

        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        response = client.responses.create(
            model=self.model,
            input=prompt,
        )
        output_text = response.output_text.strip()
        if not output_text:
            raise RuntimeError("Resposta vazia recebida da OpenAI.")
        return output_text

    def _generate_mock_response(self, prompt: str) -> str:
        state = self._extract_state(prompt)
        agent = state["agent"]
        negotiation = state["negotiation"]
        agent_name = agent["name"]
        personality = agent["personality_key"]
        participants = negotiation["participants"]
        budget = int(negotiation["budget"])
        current_proposal = negotiation.get("current_proposal")
        current_proposer = negotiation.get("current_proposer")
        rounds_remaining = int(negotiation["rounds_remaining"])
        memory = list(agent.get("memory", []))
        run_seed = int(negotiation.get("run_seed", self.seed))

        turn_seed = (
            self.seed * 97
            + run_seed * 31
            + int(negotiation["turn_number"]) * 7
            + sum(ord(char) for char in agent_name)
        )
        rng = random.Random(turn_seed)
        fairness = budget / max(len(participants), 1)
        offered_value = None if not current_proposal else int(current_proposal.get(agent_name, 0))
        trust_penalty = self._trust_penalty(memory, current_proposer)
        urgency_discount = (negotiation["max_rounds"] - rounds_remaining) * 2.5
        target_share = self._target_share(personality, fairness, budget, rng) + trust_penalty - urgency_discount

        if current_proposal is None:
            proposal = self._build_proposal(
                personality=personality,
                agent_name=agent_name,
                participants=participants,
                budget=budget,
                fairness=fairness,
                rng=rng,
                memory=memory,
            )
            return json.dumps(
                {
                    "decision": "propose",
                    "message": self._message_for(personality, "propose"),
                    "reasoning": "Nao havia proposta ativa, entao iniciei a negociacao com base no meu perfil.",
                    "proposal": proposal,
                },
                ensure_ascii=False,
            )

        if offered_value is not None and self._should_accept(
            personality=personality,
            offer=offered_value,
            target_share=target_share,
            proposal=current_proposal,
            fairness=fairness,
            rng=rng,
            rounds_remaining=rounds_remaining,
        ):
            return json.dumps(
                {
                    "decision": "accept",
                    "message": self._message_for(personality, "accept"),
                    "reasoning": (
                        f"A oferta atual de R${offered_value} atingiu meu limiar estrategico "
                        f"aproximado de R${max(int(target_share), 0)}."
                    ),
                    "proposal": None,
                },
                ensure_ascii=False,
            )

        counter_probability = self._counter_probability(personality, rounds_remaining)
        if rng.random() <= counter_probability:
            proposal = self._build_proposal(
                personality=personality,
                agent_name=agent_name,
                participants=participants,
                budget=budget,
                fairness=fairness,
                rng=rng,
                memory=memory,
            )
            return json.dumps(
                {
                    "decision": "counter",
                    "message": self._message_for(personality, "counter"),
                    "reasoning": (
                        f"Rejeitei a oferta de {current_proposer} e tentei um arranjo melhor para minha estrategia."
                    ),
                    "proposal": proposal,
                },
                ensure_ascii=False,
            )

        return json.dumps(
            {
                "decision": "reject",
                "message": self._message_for(personality, "reject"),
                "reasoning": (
                    f"A oferta atual de R${offered_value} ficou abaixo do meu limiar "
                    f"aproximado de R${max(int(target_share), 0)}."
                ),
                "proposal": None,
            },
            ensure_ascii=False,
        )

    def _extract_state(self, prompt: str) -> dict[str, object]:
        start_marker = "STATE_JSON_BEGIN"
        end_marker = "STATE_JSON_END"
        start = prompt.find(start_marker)
        end = prompt.find(end_marker)
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Nao foi possivel localizar o JSON de estado no prompt.")
        json_block = prompt[start + len(start_marker) : end].strip()
        return json.loads(json_block)

    def _target_share(
        self,
        personality: str,
        fairness: float,
        budget: int,
        rng: random.Random,
    ) -> float:
        jitter = rng.randint(-2, 3)
        if personality == "aggressive":
            return max(fairness + 9 + jitter, budget * 0.32)
        if personality == "rational":
            return fairness + 2 + jitter
        if personality == "cooperative":
            return fairness - 4 + jitter
        if personality == "chaotic":
            return fairness + rng.randint(-10, 12)
        return fairness

    def _should_accept(
        self,
        personality: str,
        offer: int,
        target_share: float,
        proposal: dict[str, int],
        fairness: float,
        rng: random.Random,
        rounds_remaining: int,
    ) -> bool:
        inequality = max(proposal.values()) - min(proposal.values())
        is_last_round = rounds_remaining <= 1

        if personality == "rational":
            variance_penalty = 4 if inequality > fairness else 0
            if rounds_remaining <= 2 and offer >= max(int(fairness - 3), 1):
                return True
            return offer >= target_share - variance_penalty

        if personality == "cooperative":
            if inequality <= fairness + 8 and offer >= target_share:
                return True
            if rounds_remaining <= 2 and inequality <= fairness + 12 and offer >= max(int(fairness - 4), 1):
                return True
            return is_last_round and offer >= max(int(fairness - 6), 1)

        if personality == "aggressive":
            if offer >= target_share:
                return True
            if rounds_remaining <= 2 and offer >= max(int(fairness + 1), 1):
                return True
            return is_last_round and offer >= max(int(fairness), 1)

        if personality == "chaotic":
            if is_last_round and offer > 0:
                return True
            mood_bonus = rng.randint(-6, 6)
            return offer + mood_bonus >= target_share

        return offer >= target_share

    def _build_proposal(
        self,
        personality: str,
        agent_name: str,
        participants: list[str],
        budget: int,
        fairness: float,
        rng: random.Random,
        memory: list[str],
    ) -> dict[str, int]:
        weights: dict[str, int] = {}

        if personality == "aggressive":
            for name in participants:
                weights[name] = 5
            weights[agent_name] = 16 + rng.randint(0, 3)
        elif personality == "rational":
            for name in participants:
                weights[name] = 10
            weights[agent_name] = 12 + rng.randint(0, 2)
            if self._recent_conflict(memory):
                for name in participants:
                    weights[name] += 1
        elif personality == "cooperative":
            for name in participants:
                weights[name] = 11
            weights[agent_name] = 11 + rng.randint(0, 1)
            if self._recent_conflict(memory):
                for name in participants:
                    weights[name] += 1
        elif personality == "chaotic":
            for name in participants:
                weights[name] = rng.randint(3, 15)
            weights[agent_name] += rng.randint(0, 5)
        else:
            for name in participants:
                weights[name] = 10

        proposal = self._weights_to_budget(weights, budget, participants, rng)
        if personality == "cooperative":
            own_value = proposal[agent_name]
            if own_value > fairness + 3:
                diff = int(own_value - fairness)
                proposal[agent_name] -= diff
                receivers = [name for name in participants if name != agent_name]
                for index in range(diff):
                    proposal[receivers[index % len(receivers)]] += 1
        return proposal

    def _weights_to_budget(
        self,
        weights: dict[str, int],
        budget: int,
        participants: list[str],
        rng: random.Random,
    ) -> dict[str, int]:
        total_weight = sum(weights.values())
        proposal = {
            name: int((weights[name] / total_weight) * budget) for name in participants
        }
        distributed = sum(proposal.values())
        remainder = budget - distributed

        if remainder > 0:
            ordering = sorted(participants, key=lambda name: (weights[name], rng.random()), reverse=True)
            for index in range(remainder):
                proposal[ordering[index % len(ordering)]] += 1

        while sum(proposal.values()) > budget:
            richest = max(participants, key=lambda name: proposal[name])
            proposal[richest] -= 1

        return proposal

    def _counter_probability(self, personality: str, rounds_remaining: int) -> float:
        if personality == "aggressive":
            return 0.85 if rounds_remaining > 2 else 0.45
        if personality == "rational":
            return 0.65 if rounds_remaining > 2 else 0.2
        if personality == "cooperative":
            return 0.45 if rounds_remaining > 2 else 0.1
        if personality == "chaotic":
            return 0.75 if rounds_remaining > 2 else 0.3
        return 0.5

    def _trust_penalty(self, memory: list[str], current_proposer: str | None) -> int:
        if not current_proposer:
            return 0
        penalty = 0
        for event in memory:
            lowered = event.lower()
            proposer = current_proposer.lower()
            if proposer in lowered and "rejeitou" in lowered:
                penalty += 2
            if proposer in lowered and "aceitou" in lowered:
                penalty -= 1
        return penalty

    def _recent_conflict(self, memory: list[str]) -> bool:
        return any("rejeitou" in event.lower() for event in memory[-3:])

    def _message_for(self, personality: str, action: str) -> str:
        lines = {
            ("aggressive", "propose"): "Quero uma divisao que premie quem lidera a mesa.",
            ("aggressive", "accept"): "Aceito porque ainda saio na frente.",
            ("aggressive", "counter"): "Essa oferta nao me serve; aqui vai algo mais serio.",
            ("aggressive", "reject"): "Nao aceito perder vantagem nessa proposta.",
            ("rational", "propose"): "Estruturei uma divisao eficiente para reduzir risco de impasse.",
            ("rational", "accept"): "Aceito porque o valor esperado esta adequado.",
            ("rational", "counter"): "Ajustei os numeros para melhorar a eficiencia da negociacao.",
            ("rational", "reject"): "Rejeito porque a proposta nao otimiza meu retorno.",
            ("cooperative", "propose"): "Sugiro uma divisao capaz de sustentar consenso.",
            ("cooperative", "accept"): "Aceito em nome de um fechamento equilibrado.",
            ("cooperative", "counter"): "Prefiro um ajuste que preserve melhor o grupo.",
            ("cooperative", "reject"): "Nao concordo com esse equilibrio atual.",
            ("chaotic", "propose"): "Mudei o ritmo da mesa com uma proposta nova.",
            ("chaotic", "accept"): "Hoje eu topo, antes que tudo desabe.",
            ("chaotic", "counter"): "Vou virar a mesa com outra distribuicao.",
            ("chaotic", "reject"): "Nao gostei do clima dessa oferta.",
        }
        return lines.get((personality, action), "Tomei uma decisao estrategica.")


def generate_response(prompt: str) -> str:
    return LLMResponder().generate_response(prompt)
