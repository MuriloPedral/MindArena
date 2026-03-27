from __future__ import annotations

import argparse
from pathlib import Path

from agents.agent import NegotiationAgent
from simulation.engine import NegotiationEngine
from utils.llm import LLMResponder


BASE_DIR = Path(__file__).resolve().parent
PROMPT_PATH = BASE_DIR / "prompts" / "agent_prompt.txt"
DATA_DIR = BASE_DIR / "data"


PERSONALITY_PRESETS = [
    {
        "name": "Gil",
        "personality_key": "aggressive",
        "personality_description": "Competitivo, dominante e orientado a maximizar ganhos pessoais.",
        "objective": "Conseguir a maior fatia possivel do valor total, mesmo pressionando os outros agentes.",
    },
    {
        "name": "Certezas",
        "personality_key": "rational",
        "personality_description": "Logico, analitico e guiado por avaliacao de risco e recompensa.",
        "objective": "Encontrar a decisao matematicamente mais vantajosa considerando o risco de impasse.",
    },
    {
        "name": "Wallace",
        "personality_key": "cooperative",
        "personality_description": "Colaborativo, diplomatico e interessado em equilibrio coletivo.",
        "objective": "Fechar um acordo que preserve consenso e gere beneficios para todos.",
    },
    {
        "name": "Piero",
        "personality_key": "chaotic",
        "personality_description": "Imprevisivel, oportunista e suscetivel a mudancas bruscas de humor.",
        "objective": "Surpreender os demais e aproveitar oportunidades inesperadas sem seguir padroes fixos.",
    },
]


def build_agents(memory_limit: int) -> list[NegotiationAgent]:
    return [
        NegotiationAgent(
            name=profile["name"],
            personality_key=profile["personality_key"],
            personality_description=profile["personality_description"],
            objective=profile["objective"],
            memory_limit=memory_limit,
        )
        for profile in PERSONALITY_PRESETS
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MindArena - Simulador de agentes inteligentes com personalidade."
    )
    parser.add_argument("--runs", type=int, default=1, help="Numero de simulacoes em sequencia.")
    parser.add_argument("--rounds", type=int, default=5, help="Numero maximo de rodadas por simulacao.")
    parser.add_argument("--budget", type=int, default=100, help="Valor total a ser dividido entre os agentes.")
    parser.add_argument("--memory-limit", type=int, default=5, help="Numero maximo de eventos guardados por agente.")
    parser.add_argument(
        "--provider",
        choices=("mock", "openai"),
        default="mock",
        help="Provedor de resposta para os agentes.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
        help="Modelo usado quando provider=openai.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente base para variacoes controladas.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
    responder = LLMResponder(provider=args.provider, model=args.model, seed=args.seed)
    scoreboard: dict[str, dict[str, int]] = {
        profile["name"]: {"wins": 0, "points": 0} for profile in PERSONALITY_PRESETS
    }

    for run_index in range(1, args.runs + 1):
        print(f"\n{'=' * 72}")
        print(f"MINDARENA | SIMULACAO {run_index}/{args.runs}")
        print(f"{'=' * 72}")

        agents = build_agents(memory_limit=args.memory_limit)
        engine = NegotiationEngine(
            agents=agents,
            total_amount=args.budget,
            max_rounds=args.rounds,
            prompt_template=prompt_template,
            response_generator=responder.generate_response,
            data_dir=DATA_DIR,
            seed=args.seed + run_index,
        )
        result = engine.run(run_id=run_index)

        if result["agreement"]:
            for agent_name, amount in result["allocation"].items():
                scoreboard[agent_name]["points"] += amount
            for winner_name in result["winners"]:
                scoreboard[winner_name]["wins"] += 1

    if args.runs > 1:
        print(f"\n{'=' * 72}")
        print("PLACAR ACUMULADO")
        print(f"{'=' * 72}")
        ranking = sorted(
            scoreboard.items(),
            key=lambda item: (item[1]["wins"], item[1]["points"]),
            reverse=True,
        )
        for name, stats in ranking:
            print(f"- {name}: vitorias={stats['wins']} | pontos={stats['points']}")


if __name__ == "__main__":
    main()
