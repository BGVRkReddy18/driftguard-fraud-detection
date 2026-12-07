DATA ?= data/creditcard.csv

install:
	pip install -r requirements.txt

train:
	python -m driftguard.train --data $(DATA) --out artifacts

api:
	DG_MODEL=artifacts/model.joblib uvicorn api.main:app --reload --port 8000

dashboard:
	DG_DATA=$(DATA) streamlit run dashboard/app.py

test:
	pytest -q

benchmark:
	python -m driftguard.run_experiments --exp main --data $(DATA) --seeds 0 --scenarios sudden gradual none \
		--methods Static-GBM Periodic-GBM DriftGuard && cp results/main.csv results/benchmark.csv

docker-up:
	docker compose run --rm train && docker compose up --build

.PHONY: install train api dashboard test benchmark docker-up
