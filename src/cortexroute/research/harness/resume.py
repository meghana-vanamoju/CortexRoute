"""Crash-safe checkpoints and attempt reservation tracking."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cortexroute.research.ids import sha256_hex
from cortexroute.research.schemas.common import AttemptReservationState
from cortexroute.research.schemas.manifest import AttemptReservation


@dataclass
class ReservationLedger:
    path: Path

    def append(self, reservation: AttemptReservation) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(reservation.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def load(self) -> list[AttemptReservation]:
        if not self.path.exists():
            return []
        items: list[AttemptReservation] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if not text:
                    continue
                items.append(AttemptReservation.model_validate(json.loads(text)))
        return items

    def latest_state_by_key(self) -> dict[str, AttemptReservationState]:
        states: dict[str, AttemptReservationState] = {}
        for r in self.load():
            key = observation_key(
                r.experiment_id, r.query_id, r.model_key, r.repetition, r.config_hash
            )
            states[key] = r.state
        return states


def observation_key(
    experiment_id: str, query_id: str, model_key: str, repetition: int, config_hash: str
) -> str:
    return sha256_hex(
        {
            "experiment_id": experiment_id,
            "query_id": query_id,
            "model_key": model_key,
            "repetition": repetition,
            "config_hash": config_hash,
        }
    )


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
