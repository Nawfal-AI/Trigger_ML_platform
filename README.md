# Trigger ML Platform

[![CI](https://github.com/Nawfal-AI/Trigger_ML_platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Nawfal-AI/Trigger_ML_platform/actions/workflows/ci.yml)

A small ML platform for low latency event selection, inspired by LHC trigger systems. It classifies particle jets (gluon, quark, W, Z, top), checks a fixed point C++ version of the model against Python bit for bit, promotes models through a quality gate, serves them over HTTP and queues training for two teams on Kubernetes.

It shows the parts a model needs beyond training: reproducibility, a latency check, controlled release, rollback, monitoring and shared compute. This is a personal learning project. It is not affiliated with CERN and is not trigger software.

## Contents

[Features](#features) · [Architecture](#architecture) · [Installation](#installation) · [Usage](#usage) · [Configuration](#configuration) · [Results](#results) · [Limitations](#limitations) · [Contributing](#contributing) · [License](#license)

## Features

* Training with NumPy, or with PyTorch on CUDA, MPS or CPU
* Fixed point evaluation with a precision scan
* Generated C++ inference with a parity and latency check
* File based model registry with a promotion gate and rollback
* HTTP service with readiness, metrics and input drift detection
* Kueue queues with quota borrowing on a local Kubernetes cluster
* CI that runs the tests, the PyTorch path and the Kubernetes demo

## Architecture

```
data (hls4ml LHC jets or synthetic)
  → train
  → fixed point evaluation
  → C++ generation, parity check, latency
  → registry, promotion gate, rollback
  → HTTP service (/predict, /ready, /metrics)
```

| Path | Contents |
|---|---|
| `trigger/` | Data, model, quantisation, C++ generation, registry, service |
| `gpu/` | PyTorch training and ONNX benchmark |
| `k8s/` | kind cluster, Kueue queues, deployment, queue demo |
| `tests/` | Unit tests |
| `docs/evidence/` | Raw results |

## Installation

Prerequisites: Python 3.12 and a C++17 compiler. The Kubernetes demo also needs Docker (for example through Colima), kind and kubectl.

```bash
git clone https://github.com/Nawfal-AI/Trigger_ML_platform.git
cd Trigger_ML_platform
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
```

For the real dataset and PyTorch:

```bash
pip install -r requirements-full.txt
```

## Usage

Run the pipeline on synthetic data, then serve the production model:

```bash
make run
make serve
```

In a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -d '{"features": [[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]]}'
```

Example response from a synthetic model:

```json
{"version": "v1", "classes": ["g"], "probabilities": [[0.4261, 0.0141, 0.034, 0.1743, 0.3515]]}
```

Other commands:

```bash
curl http://127.0.0.1:8000/metrics
python3 -m trigger.loadtest
python3 -m trigger rollback
```

Real data and accelerator training:

```bash
python3 -m trigger run --source openml
python3 -m gpu.train_torch --source openml
python3 -m trigger run --source openml --weights artifacts_gpu/torch_weights.npz
```

Kubernetes:

```bash
make cluster
make queue
make deploy
kubectl port-forward svc/trigger 8000:8000
make clean
```

## Configuration

No environment variables or secrets are needed.

| Setting | Where |
|---|---|
| Data source, epochs, seed, output folders | `python3 -m trigger run --help` |
| Host and port | `python3 -m trigger serve --help` |
| Promotion thresholds | `GATE` in `trigger/registry.py` |
| Team quotas | `k8s/kueue.yaml` |

A model is promoted only if accuracy and signal efficiency are high enough, fixed point loses at most 0.02 efficiency, C++ matches Python exactly, p99 latency is within budget, and it is not worse than the production model from the same data source.

## Results

### Model quality (MacBook Pro M3, 23 December 2026)

hls4ml LHC jets, test split. Signal efficiency is measured at 10% background acceptance.

| Model | Accuracy | Signal efficiency, float | Signal efficiency, fixed <16,6> |
|---|---|---|---|
| NumPy trained | 0.767 | 0.831 | 0.831 |
| PyTorch trained (MPS) | 0.765 | 0.828 | 0.828 |

* C++ matched the Python fixed point emulation on all 2,000 vectors checked, at about 1.1 µs p50 and 3.3 µs p99 on the CPU.
* At 8 bits, validation accuracy of the PyTorch model fell from 0.764 to 0.646.

### Training and inference speed

| Measurement | MacBook Pro M3 | Kaggle T4 |
|---|---|---|
| Training fp32, samples per second | 1,859,293 (MPS) | 613,116 (CUDA) |
| Training AMP, samples per second | not run | 430,657 |
| PyTorch CPU, batch 1, p50 | 11.6 µs | 60.2 µs |
| ONNX Runtime CPU, p50 | 3.0 µs | 13.7 µs |
| ONNX Runtime INT8 CPU, p50 | 4.4 µs | 23.0 µs |

These are single runs. AMP and INT8 were slower for this very small model. INT8 accuracy has not been measured.

### Kubernetes (local kind cluster, MacBook Pro M3)

| Four jobs from one team | Peak running | Time to finish all |
|---|---|---|
| With borrowing | 4 | 24.9 s |
| Without borrowing | 2 | 49.9 s |

Each job includes a fixed 20 second sleep, so this shows queueing behaviour, not training speed. A load test of the deployed synthetic model through port forwarding completed 2,000 requests with 0 errors (p50 2.53 ms, p99 4.67 ms).

Raw outputs are in `docs/evidence/`.

## Limitations

* Synthetic data is used by tests, CI and the container image. Its scores say nothing about physics.
* C++ latency is measured on a general purpose CPU. It is not FPGA or hls4ml synthesis.
* Kueue runs on a single node cluster with CPU quotas in place of accelerators.
* The registry is file based with a single writer. The service has no authentication.
* Drift is computed per replica over a rolling window.

## Contributing

Bug reports and pull requests are welcome. For major changes, please open an issue first. Run `make test` before submitting.

## Acknowledgements

* [hls4ml LHC jet dataset](https://www.openml.org/d/42468) from OpenML
* [hls4ml](https://github.com/fastmachinelearning/hls4ml), which inspired the fixed point approach
* [Kueue](https://kueue.sigs.k8s.io), PyTorch and ONNX Runtime

Developed with AI assistance.

## License

[MIT](LICENSE)
