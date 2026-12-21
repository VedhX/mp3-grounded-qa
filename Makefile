.PHONY: install test selftest qdrant ingest ask eval sweep run-ui run-api format

install:
	pip install -r requirements.txt

test:
	pytest tests/

selftest:
	python mp3_grounded_qa.py selftest

# Starts a local Qdrant in Docker unless one is already answering on port 6333
qdrant:
	@if curl -sf http://localhost:6333/healthz >/dev/null; then \
		echo "Qdrant is already running on http://localhost:6333"; \
	elif docker start qdrant-grounded-qa >/dev/null 2>&1; then \
		echo "Started the existing qdrant-grounded-qa container"; \
	else \
		docker run -d --name qdrant-grounded-qa -p 6333:6333 -v qdrant_grounded_qa:/qdrant/storage qdrant/qdrant; \
	fi

ingest:
	python mp3_grounded_qa.py ingest

ask:
	python mp3_grounded_qa.py ask

# Saves the evaluation table (the graded artifact) and also writes mp3_answers.md. The table is
# written to a temporary file first, so a failed run never overwrites a good mp3_eval.txt.
eval:
	@python mp3_grounded_qa.py eval > mp3_eval.tmp || { rm -f mp3_eval.tmp; exit 1; }
	@mv mp3_eval.tmp mp3_eval.txt
	@cat mp3_eval.txt

sweep:
	python mp3_grounded_qa.py sweep

run-ui:
	streamlit run ui/app.py

run-api:
	uvicorn api.main:app --reload

format:
	black src tests api config
	isort src tests api config
