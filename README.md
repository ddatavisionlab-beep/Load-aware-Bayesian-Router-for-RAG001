# Redact: Load-aware Bayesian Router for RAG

## Quickstart (CLI)
```bash
python -m redact --config redact/config.sample.json --query "eu compliance rag"
```

## API
```bash
uvicorn redact.server:create_app --factory --host 0.0.0.0 --port 8000 --reload --log-level info --env-file none --app-dir . --reload-dir . --workers 1 --loop asyncio --http h11 --proxy-headers --forwarded-allow-ips "*" --lifespan on --interface asgi3 --timeout-keep-alive 5 --timeout-graceful-shutdown 5
```
Then POST:
```bash
curl -X POST http://localhost:8000/answer \
  -H 'Content-Type: application/json' \
  -d '{"query": "eu compliance rag"}'
```

## Config
See `redact/config.sample.json` for route weights and penalties.
