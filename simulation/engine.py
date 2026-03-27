from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

from agents.agent import NegotiationAgent
from utils.logger import SimulationLogger


class NegotiationEngine:
    def __init__(
        self,
        agents: list[NegotiationAgent],
        total_amount: int,
        max_rounds: int,
        prompt_template: str,
        response_generator: Callable[[str], str],
        data_dir: Path,
        seed: int = 42,
    ) -> None:
        self.agents = agents
        self.total_amount = total_amount
        self.max_rounds = max_rounds
        self.prompt_template = prompt_template
        self.response_generator = response_generator
        self.data_dir = data_dir
        self.seed = seed
        self.rng = random.Random(seed)
        self.logger = SimulationLogger()
        self.current_proposal: dict[str, int] | None = None
        self.current_proposer: str | None = None
        self.accepted_by: set[str] = set()
        self.turn_index = 0

    def run(self, run_id: int = 1) -> dict[str, object]:
        self.logger.record_meta(
            event_type="simulation_start",
            message=f"Simulacao iniciada com {len(self.agents)} agentes e budget R${self.total_amount}.",
            payload={
                "run_id": run_id,
                "seed": self.seed,
                "agents": [agent.name for agent in self.agents],
            },
        )
        print(
            f"Agentes: {', '.join(agent.name for agent in self.agents)} | "
            f"Orcamento total: R${self.total_amount} | Max rodadas: {self.max_rounds}"
        )

        for round_number in range(1, self.max_rounds + 1):
            self.logger.print_round_header(round_number)

            for agent in self.agents:
                self.turn_index += 1
                state = self._build_state(agent, round_number)
                decision = agent.decide(
                    prompt_template=self.prompt_template,
                    state=state,
                    response_generator=self.response_generator,
                )
                outcome = self._apply_decision(agent, round_number, decision)
                if outcome:
                    return self._finalize_success(run_id, round_number)

            if self.current_proposal:
                pending = [
                    agent.name
                    for agent in self.agents
                    if agent.name not in self.accepted_by
                ]
                self._broadcast_memory(
                    f"Fim da rodada {round_number}: a proposta de {self.current_proposer} segue ativa "
                    f"e aguarda resposta de {', '.join(pending)}."
                )

        return self._finalize_failure(run_id)

    def _build_state(self, agent: NegotiationAgent, round_number: int) -> dict[str, object]:
        recent_events = self.logger.tail(limit=5)
        return {
            "run_seed": self.seed,
            "round_number": round_number,
            "max_rounds": self.max_rounds,
            "turn_number": self.turn_index,
            "budget": self.total_amount,
            "participants": [participant.name for participant in self.agents],
            "agent_name": agent.name,
            "current_proposal": self.current_proposal,
            "current_proposer": self.current_proposer,
            "accepted_by": sorted(self.accepted_by),
            "rounds_remaining": self.max_rounds - round_number + 1,
            "recent_events": recent_events,
            "memory_limit": agent.memory_limit,
        }

    def _apply_decision(
        self,
        agent: NegotiationAgent,
        round_number: int,
        decision: dict[str, object],
    ) -> bool:
        action = str(decision["decision"])
        message = str(decision["message"])
        proposal = decision.get("proposal")

        if self.current_proposal is None:
            valid_proposal = self._validate_proposal(proposal)
            if action not in {"propose", "counter"} or not valid_proposal:
                valid_proposal = self._fallback_equal_split()
                message = (
                    f"{message} | Fallback: proposta invalida ou ausente, entao foi usada divisao equilibrada."
                )
                action = "propose"
            self.current_proposal = valid_proposal
            self.current_proposer = agent.name
            self.accepted_by = {agent.name}
            summary = (
                f"{agent.name} abriu a negociacao com proposta {self._format_currency_map(valid_proposal)}. "
                f"Mensagem: {message}"
            )
            self.logger.record_turn(
                round_number=round_number,
                actor=agent.name,
                action=action,
                message=summary,
                payload={
                    "proposal": valid_proposal,
                    "reasoning": decision.get("reasoning"),
                    "accepted_by": sorted(self.accepted_by),
                },
            )
            self._broadcast_memory(summary)
            return len(self.accepted_by) == len(self.agents)

        if action == "accept":
            self.accepted_by.add(agent.name)
            summary = (
                f"{agent.name} aceitou a proposta atual de {self.current_proposer}: "
                f"{self._format_currency_map(self.current_proposal)}. Comentario: {message}"
            )
            self.logger.record_turn(
                round_number=round_number,
                actor=agent.name,
                action=action,
                message=summary,
                payload={
                    "accepted_by": sorted(self.accepted_by),
                    "reasoning": decision.get("reasoning"),
                },
            )
            self._broadcast_memory(summary)
            return len(self.accepted_by) == len(self.agents)

        valid_proposal = self._validate_proposal(proposal)
        if action in {"counter", "propose"} and valid_proposal:
            self.current_proposal = valid_proposal
            self.current_proposer = agent.name
            self.accepted_by = {agent.name}
            summary = (
                f"{agent.name} rejeitou a proposta anterior e enviou contraproposta "
                f"{self._format_currency_map(valid_proposal)}. Comentario: {message}"
            )
            self.logger.record_turn(
                round_number=round_number,
                actor=agent.name,
                action="counter",
                message=summary,
                payload={
                    "proposal": valid_proposal,
                    "reasoning": decision.get("reasoning"),
                },
            )
            self._broadcast_memory(summary)
            return False

        summary = (
            f"{agent.name} rejeitou a proposta atual de {self.current_proposer}. "
            f"Comentario: {message} Nenhuma contraproposta valida foi enviada."
        )
        self.logger.record_turn(
            round_number=round_number,
            actor=agent.name,
            action="reject",
            message=summary,
            payload={"reasoning": decision.get("reasoning")},
        )
        self._broadcast_memory(summary)
        self.current_proposal = None
        self.current_proposer = None
        self.accepted_by = set()
        return False

    def _validate_proposal(self, proposal: object) -> dict[str, int] | None:
        if not isinstance(proposal, dict):
            return None

        expected_names = {agent.name for agent in self.agents}
        proposal_names = {str(name) for name in proposal.keys()}
        if proposal_names != expected_names:
            return None

        normalized: dict[str, int] = {}
        total = 0
        for name, amount in proposal.items():
            if not isinstance(amount, int):
                return None
            if amount < 0:
                return None
            normalized[str(name)] = amount
            total += amount

        if total != self.total_amount:
            return None
        return normalized

    def _fallback_equal_split(self) -> dict[str, int]:
        base_value = self.total_amount // len(self.agents)
        proposal = {agent.name: base_value for agent in self.agents}
        remaining = self.total_amount - (base_value * len(self.agents))
        for agent in self.agents[:remaining]:
            proposal[agent.name] += 1
        return proposal

    def _finalize_success(self, run_id: int, round_number: int) -> dict[str, object]:
        assert self.current_proposal is not None
        top_value = max(self.current_proposal.values())
        winners = sorted(
            [name for name, amount in self.current_proposal.items() if amount == top_value]
        )
        summary = {
            "agreement": True,
            "allocation": self.current_proposal,
            "winners": winners,
            "tie": len(winners) > 1,
            "round_reached": round_number,
            "accepted_by": sorted(self.accepted_by),
            "proposer": self.current_proposer,
        }
        result_text = (
            f"Acordo fechado na rodada {round_number}: {self._format_currency_map(self.current_proposal)} | "
            f"Vencedor(es): {', '.join(winners)}"
        )
        self.logger.record_meta(
            event_type="simulation_result",
            message=result_text,
            payload=summary,
        )
        print(f"\nRESULTADO FINAL: {result_text}")
        self._persist(run_id, summary)
        return summary

    def _finalize_failure(self, run_id: int) -> dict[str, object]:
        summary = {
            "agreement": False,
            "allocation": {},
            "winners": [],
            "tie": False,
            "round_reached": self.max_rounds,
            "accepted_by": [],
            "proposer": None,
        }
        result_text = "Nenhum acordo foi alcancado dentro do limite de rodadas. Todos perdem."
        self.logger.record_meta(
            event_type="simulation_result",
            message=result_text,
            payload=summary,
        )
        print(f"\nRESULTADO FINAL: {result_text}")
        self._persist(run_id, summary)
        return summary

    def _persist(self, run_id: int, summary: dict[str, object]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.data_dir / f"simulation_run_{run_id:02d}.json"
        payload = {
            "summary": summary,
            "events": self.logger.export(),
        }
        log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Log salvo em: {log_path}")

    def _broadcast_memory(self, event: str) -> None:
        for participant in self.agents:
            participant.remember(event)

    def _format_currency_map(self, proposal: dict[str, int]) -> str:
        parts = [f"{name}=R${amount}" for name, amount in proposal.items()]
        return "{" + ", ".join(parts) + "}"
