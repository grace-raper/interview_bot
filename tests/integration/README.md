# Integration Tests

These tests exercise the full LLM pipeline and are marked with `@pytest.mark.integration`. They are deselected by default via `pytest.ini`.

## Running

Set your API key and enable integration tests:

```bash
env REPLICATE_API_KEY="..." pytest -m integration
```

## Tests

- **Reachability:** basic `LLMClient.complete()` returns non-empty string.
- **Full pipeline smoke:** runs `data/sample_session.json` through the pipeline and validates `CandidateEvaluation` shape.
- **Retry smoke:** uses `httpx.MockTransport` to force one bad JSON response, then a good response, ensuring retry/parse works end-to-end.
