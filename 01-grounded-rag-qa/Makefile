# Convenience targets. Everything here runs on the lexical backend with no downloads.
# `PYTHONPATH=src` makes the package importable without an editable install.

PY ?= python3
export PYTHONPATH := src

.PHONY: help install test demo eval casestudy ask bench clean

help:
	@echo "make install    - install core (lexical) dependencies"
	@echo "make test       - run the unit tests"
	@echo "make demo       - end-to-end: answer a question + run eval + case study"
	@echo "make eval       - run the quality harness over the sample QA set"
	@echo "make casestudy  - run the grounded-vs-ungrounded headline comparison"
	@echo "make ask Q='...' - answer a single question"
	@echo "make bench      - run the real 2WikiMultiHop neural benchmark (needs neural extras)"

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

demo: scripts/run_demo.sh
	bash scripts/run_demo.sh

eval:
	$(PY) -m groundedrag.cli eval --config config/default.yaml --out runs/eval_report.json

casestudy:
	$(PY) -m groundedrag.cli casestudy --config config/default.yaml

# The real multi-hop benchmark (Move 1). Needs `pip install -r requirements-neural.txt`.
# Downloads 2WikiMultiHop dev + FLAN-T5-large on first run; takes a few minutes on CPU.
bench:
	$(PY) -m groundedrag.cli bench --backend neural --generator-model google/flan-t5-large \
		--limit 150 --strip-gold 30 --out results/neural.json

ask:
	$(PY) -m groundedrag.cli ask "$(Q)"

clean:
	rm -rf runs artifacts **/__pycache__ .pytest_cache
