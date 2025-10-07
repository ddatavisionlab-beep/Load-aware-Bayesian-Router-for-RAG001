import argparse
import json
from pathlib import Path

from .config import load_config
from .orchestrator import Orchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description="Redact RAG Bayesian router demo")
    parser.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.sample.json")), help="Path to config JSON")
    parser.add_argument("--query", type=str, default="eu compliance rag", help="User query")
    args = parser.parse_args()

    cfg = load_config(args.config)
    orch = Orchestrator(cfg)
    orch.index_demo()
    answer, post = orch.answer(args.query)
    print(answer)
    print("\nPosteriors:")
    print(json.dumps(post, indent=2))


if __name__ == "__main__":
    main()
