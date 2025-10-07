from typing import Dict, List, Tuple

from .agents import Agent, create_agent
from .config import AppConfig, load_config, route_weights_from_config
from .retrieval import InMemoryRetriever, RetrievedChunk
from .router import BayesianRouter


class Orchestrator:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.router = BayesianRouter(
            route_weights=route_weights_from_config(cfg),
            penalties={
                "latency": cfg.penalties.latency,
                "cost": cfg.penalties.cost,
                "compliance": cfg.penalties.compliance,
            },
        )

        # instantiate agents per route
        self.route_id_to_agent: Dict[str, Agent] = {}
        for r in cfg.routes:
            self.route_id_to_agent[r.id] = create_agent(r.id, r.region, r.skills)

        # trivial retriever (placeholder)
        self.retriever = InMemoryRetriever()

    def index_demo(self) -> None:
        # seed some demo documents across regions
        self.retriever.add_document("EU", "Документ ЕС о персональных данных и локализации хранения.")
        self.retriever.add_document("US", "US regulation on data processing and cloud regions.")
        self.retriever.add_document("EU", "Европейские рекомендации по RAG и комплаенсу.")
        self.retriever.add_document("US", "Latency optimization strategies for multi-region retrieval.")

    def _build_context(self, query: str) -> Dict[str, Dict]:
        # naive feature and telemetry setup; replace with real signals in production
        features: List[float] = [1.0, 0.7, 0.4, 0.2, -0.1]
        return {
            r.id: {
                "utilization": 0.25 if r.region == "EU" else 0.5,
                "region_prior": 0.9 if ("eu" in query.lower() or r.region == "EU") else 0.6,
                "features": features,
                "latency_ms": 220.0 if r.region == "EU" else 300.0,
                "cost_usd": 0.015 if r.region == "EU" else 0.02,
                "compliance_risk": 0.1 if r.region == "EU" else 0.2,
            }
            for r in self.cfg.routes
        }

    def answer(self, query: str) -> Tuple[str, Dict[str, float]]:
        ctx = self._build_context(query)
        selected, posteriors = self.router.select_route(ctx)

        # pick region for retrieval based on selected route
        region = next((r.region for r in self.cfg.routes if r.id == selected), None)
        evidence: List[RetrievedChunk] = self.retriever.search(query, k=5, region=region)

        agent = self.route_id_to_agent[selected]
        response = agent.generate(query, evidence, context={"region": region})
        return response, posteriors
