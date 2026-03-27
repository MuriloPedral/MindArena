from __future__ import annotations

from datetime import datetime


class SimulationLogger:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    def print_round_header(self, round_number: int) -> None:
        print(f"\n--- Rodada {round_number} ---")

    def record_turn(
        self,
        round_number: int,
        actor: str,
        action: str,
        message: str,
        payload: dict[str, object] | None = None,
    ) -> None:
        entry = {
            "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "kind": "turn",
            "round": round_number,
            "actor": actor,
            "action": action,
            "message": message,
            "payload": payload or {},
        }
        self.events.append(entry)
        print(f"[{actor} | {action}] {message}")

    def record_meta(
        self,
        event_type: str,
        message: str,
        payload: dict[str, object] | None = None,
    ) -> None:
        entry = {
            "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "kind": event_type,
            "message": message,
            "payload": payload or {},
        }
        self.events.append(entry)

    def tail(self, limit: int = 5) -> list[dict[str, object]]:
        return self.events[-limit:]

    def export(self) -> list[dict[str, object]]:
        return list(self.events)
