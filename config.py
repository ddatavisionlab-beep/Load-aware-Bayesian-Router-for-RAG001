import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class RouteConfig:
    id: str
    region: str
    skills: List[str]
    weights: List[float]


@dataclass
class Penalties:
    latency: float = 0.4
    cost: float = 0.3
    compliance: float = 0.8


@dataclass
class AppConfig:
    routes: List[RouteConfig]
    penalties: Penalties

    @staticmethod
    def from_dict(d: Dict) -> "AppConfig":
        routes = [
            RouteConfig(
                id=str(r["id"]),
                region=str(r["region"]),
                skills=list(r.get("skills", [])),
                weights=[float(x) for x in r.get("weights", [])],
            )
            for r in d.get("routes", [])
        ]
        pen = d.get("penalties", {})
        penalties = Penalties(
            latency=float(pen.get("latency", 0.4)),
            cost=float(pen.get("cost", 0.3)),
            compliance=float(pen.get("compliance", 0.8)),
        )
        return AppConfig(routes=routes, penalties=penalties)


def load_config(path: str) -> AppConfig:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return AppConfig.from_dict(data)


def route_weights_from_config(cfg: AppConfig) -> Dict[str, List[float]]:
    return {r.id: r.weights for r in cfg.routes}
