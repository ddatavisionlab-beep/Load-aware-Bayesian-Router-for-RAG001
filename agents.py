from typing import Dict, List, Sequence

from .retrieval import RetrievedChunk


class Agent:
    def __init__(self, route_id: str, skills: List[str]) -> None:
        self.route_id = route_id
        self.skills = skills

    def generate(self, query: str, evidence: Sequence[RetrievedChunk], context: Dict) -> str:
        # Placeholder generation: stitch together top evidence
        joined = " \n".join(chunk.text for chunk in evidence[:3]) if evidence else ""
        return f"[route={self.route_id}] {query}\nEVIDENCE:\n{joined}"


class EuDomainAgent(Agent):
    def generate(self, query: str, evidence: Sequence[RetrievedChunk], context: Dict) -> str:
        # Could add EU-specific compliance formatting or terminology normalization here
        return super().generate(query, evidence, context)


class UsGeneralAgent(Agent):
    def generate(self, query: str, evidence: Sequence[RetrievedChunk], context: Dict) -> str:
        # Could add latency-optimized summarization or cost-aware truncation here
        return super().generate(query, evidence, context)


def create_agent(route_id: str, region: str, skills: List[str]) -> Agent:
    if region.upper() == "EU":
        return EuDomainAgent(route_id, skills)
    return UsGeneralAgent(route_id, skills)
