CONFIG ?= configs/pilot.yaml

.PHONY: setup test data evaluate all

setup:
	pip install -e ".[dev]"

test:
	pytest -q

data:
	python -m volatility_from_text.steps.build_universe --config $(CONFIG)
	python -m volatility_from_text.steps.align_filings --config $(CONFIG)
	python -m volatility_from_text.steps.build_panel --config $(CONFIG)
	python -m volatility_from_text.steps.extract_risk_sections --config $(CONFIG)
	python -m volatility_from_text.steps.build_text_features --config $(CONFIG)

evaluate:
	python -m volatility_from_text.steps.evaluate --config $(CONFIG)

all:
	@echo "Pipeline not built yet"