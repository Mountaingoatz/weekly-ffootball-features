SHELL := /bin/bash

SEASONS ?= 2024

.PHONY: ingest features train api dashboard

ingest:
	uv run python -m app.backend.etl.ingest --seasons $(SEASONS)

features:
	uv run python -m app.backend.etl.features

train:
	uv run python -m app.backend.etl.train

api:
	uv run uvicorn app.backend.api:app --reload --port 8000

dashboard:
	uv run streamlit run app/dashboard/streamlit_app.py --server.port 8501
