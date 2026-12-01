.PHONY: check test gpu-test up k8s-up k8s-demo report
MODEL_V1_ID ?= distilbert/distilbert-base-uncased-finetuned-sst-2-english

check:
	uv run ruff check . && uv run ruff format --check . && uv run mypy app bench

test:
	uv run pytest -m "not gpu" -q

gpu-test:
	uv run pytest -m gpu -q

up:
	docker compose up --build

k8s-up:
	minikube status || minikube start --cpus=8 --memory=12g
	minikube addons enable metrics-server
	minikube image build -t inference-server:dev \
	  --build-opt=target=runtime-cpu --build-opt=build-arg=MODEL_V1_ID=$(MODEL_V1_ID) .
	kubectl apply -f k8s/
	kubectl rollout status deploy/inference-server --timeout=300s

# Expects k8s-up. Start `minikube service --url inference-server` in another terminal and pass its URL.
k8s-demo:
	uv run python -m bench.k8s_ramp --host $(HOST)

report:
	uv run python -m bench.report
