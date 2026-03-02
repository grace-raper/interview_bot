.PHONY: eval tests coverage integration all all-test consistency

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
SESSION ?= data/sample_session.json
TRIALS ?= 3
MAX_VARIANCE ?= 0.15

# Run the sample evaluation (requires REPLICATE_API_KEY in env)
eval:
	$(PYTHON) scripts/evaluate_session.py $(SESSION)

# Default unit test suite (integration deselected by pytest.ini)
tests:
	$(PYTEST)

# Unit tests with coverage (90%% threshold enforced via pyproject)
coverage:
	$(PYTEST) --cov --cov-report=term-missing

# Integration tests only (requires REPLICATE_API_KEY in env)
integration:
	$(PYTEST) -m integration

# All tests, including integration
all all-test:
	$(PYTEST) -m "integration or not integration"

# LLM consistency/drift testing (requires REPLICATE_API_KEY)
consistency:
	$(PYTHON) scripts/test_consistency.py --trials $(TRIALS) --max-variance $(MAX_VARIANCE) --session $(SESSION)
