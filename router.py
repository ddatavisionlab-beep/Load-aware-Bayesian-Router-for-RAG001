import math
import random
from typing import Dict, List, Tuple


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _dot(a: List[float], b: List[float]) -> float:
    n = min(len(a), len(b))
    return sum(a[i] * b[i] for i in range(n))


def _clamp(x: float, lo: float = 1e-9, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


class BayesianRouter:
    """
    A lightweight Bayesian router with load-aware priors and soft penalties.

    - Prior combines empirical success rate (Beta) and capacity prior (1 - utilization) * region_prior.
    - Likelihood is a sigmoid(dot(weights, features)) with multiplicative penalties for latency, cost, compliance risk.
    - Thompson Sampling drives exploration.
    """

    def __init__(
        self,
        route_weights: Dict[str, List[float]],
        penalties: Dict[str, float],
    ) -> None:
        self.route_weights = route_weights
        self.penalties = {
            "latency": float(penalties.get("latency", 0.4)),
            "cost": float(penalties.get("cost", 0.3)),
            "compliance": float(penalties.get("compliance", 0.8)),
        }
        # Beta priors (success/failure) per route
        self.alpha_beta: Dict[str, List[float]] = {r: [1.0, 1.0] for r in route_weights.keys()}

    @staticmethod
    def capacity_prior(utilization: float, region_prior: float) -> float:
        # utilization in [0,1]; region_prior in (0,1]
        return _clamp((1.0 - _clamp(utilization)) * _clamp(region_prior))

    def likelihood(
        self,
        route_id: str,
        features: List[float],
        latency_ms: float,
        cost_usd: float,
        compliance_risk: float,
    ) -> float:
        weights = self.route_weights[route_id]
        base = _sigmoid(_dot(weights, features))

        # Normalize soft penalties into [0,1]
        latency_norm = _clamp(latency_ms / 800.0)  # assume 800ms is "high"
        cost_norm = _clamp(cost_usd / 0.03)  # normalize vs 3 cents
        compliance_norm = _clamp(compliance_risk)

        score = base
        score *= (1.0 - self.penalties["latency"] * latency_norm)
        score *= (1.0 - self.penalties["cost"] * cost_norm)
        score *= (1.0 - self.penalties["compliance"] * compliance_norm)

        return _clamp(score)

    @staticmethod
    def posterior(prior: float, likelihood: float) -> float:
        return _clamp(prior * likelihood)

    def select_route(self, context: Dict[str, Dict]) -> Tuple[str, Dict[str, float]]:
        """
        context[route_id] = {
            "utilization": float,
            "region_prior": float,
            "features": List[float],
            "latency_ms": float,
            "cost_usd": float,
            "compliance_risk": float,
        }
        """
        posteriors: Dict[str, float] = {}
        samples: Dict[str, float] = {}

        for route_id, info in context.items():
            a, b = self.alpha_beta.get(route_id, [1.0, 1.0])
            empirical = a / (a + b)
            cap_prior = self.capacity_prior(info["utilization"], info["region_prior"])
            prior = _clamp(empirical * cap_prior)

            like = self.likelihood(
                route_id,
                info["features"],
                float(info["latency_ms"]),
                float(info["cost_usd"]),
                float(info["compliance_risk"]),
            )

            post = self.posterior(prior, like)
            posteriors[route_id] = post

        # Thompson sampling: sample from Beta and scale by posterior
        for route_id in posteriors.keys():
            a, b = self.alpha_beta.get(route_id, [1.0, 1.0])
            sample = random.betavariate(a, b) * posteriors[route_id]
            samples[route_id] = sample

        selected = max(samples.items(), key=lambda kv: kv[1])[0]
        return selected, posteriors

    def update_feedback(self, route_id: str, good: bool) -> None:
        a, b = self.alpha_beta.get(route_id, [1.0, 1.0])
        if good:
            self.alpha_beta[route_id] = [a + 1.0, b]
        else:
            self.alpha_beta[route_id] = [a, b + 1.0]
