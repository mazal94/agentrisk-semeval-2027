.PHONY: install test lint folds eda baselines submit-median
install: ; uv pip install -e ".[dev,hf]"
test: ; pytest -q
lint: ; ruff check . && ruff format --check .
folds: ; agentrisk folds --hf
eda: ; agentrisk eda --hf
baselines: ; agentrisk baselines --hf
submit-median: ; agentrisk submit-median --hf
