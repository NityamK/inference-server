---
name: k8s-up
description: Bring up (or refresh) the inference server on minikube — build image into minikube, apply k8s/ manifests, verify probes and HPA, and optionally run the autoscaling demo (E5).
disable-model-invocation: true
argument-hint: "[demo]"
---

Deploy to local Kubernetes. Steps:

1. `minikube status`; if not running, show me the start command
   (`minikube start --cpus=<n> --memory=<m>` sized to my machine) and run it after I confirm.
2. Ensure `minikube addons enable metrics-server` is on (HPA needs it). Verify with `kubectl top nodes`
   (may take ~60 s to report).
3. Build the CPU image directly into minikube: `minikube image build -t inference-server:dev --build-opt=target=runtime-cpu .`
   (or `eval $(minikube docker-env)` + `docker build`). Pods use `imagePullPolicy: IfNotPresent`.
4. `kubectl apply -f k8s/` then `kubectl rollout status deploy/inference-server --timeout=300s`.
   If it stalls: `kubectl describe pod`, check startupProbe timing vs model load time, and resource limits (OOMKilled?).
5. Verify: `kubectl get hpa`, port-forward the service, `curl /ready` and one `/predict`.
6. If the argument is `demo`: run the E5 ramp via the `/bench E5` procedure against the port-forwarded
   service while recording `kubectl get hpa -w` and `kubectl get pods -w` output with timestamps into
   `results/<date>-E5/`. Report when replicas went 2→N and the p99 during scale-out.
   Note: port-forward can bottleneck; prefer `minikube service --url` or run Locust inside the cluster if RPS plateaus.

Explain each Kubernetes concept briefly as you go (probes, HPA behavior, rolling update) — I'm learning.
