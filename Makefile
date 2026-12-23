KUEUE=v0.20.6
.PHONY: test run serve cluster queue deploy clean
test:
	python3 -m unittest -v
run:
	python3 -m trigger run
serve:
	python3 -m trigger serve
cluster:
	kind get clusters | grep -qx kind || kind create cluster --config k8s/kind.yaml
	kubectl config use-context kind-kind
	docker build -t trigger:dev .
	kind load docker-image trigger:dev
	kubectl apply --server-side -f https://github.com/kubernetes-sigs/kueue/releases/download/$(KUEUE)/manifests.yaml
	kubectl wait deploy/kueue-controller-manager -n kueue-system --for=condition=available --timeout=5m
	for i in 1 2 3 4 5 6; do kubectl apply -f k8s/kueue.yaml && exit 0; sleep 10; done; exit 1
queue:
	python3 k8s/queue_demo.py
deploy:
	kubectl apply -f k8s/serve.yaml
	kubectl rollout status deploy/trigger --timeout=3m
clean:
	kind delete cluster
