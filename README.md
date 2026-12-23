# trigger-ml-platform

A small ML platform for low-latency event selection, inspired by LHC trigger systems. It classifies jets (gluon, quark, W, Z, top), verifies a fixed-point C++ version bit for bit, promotes models through a gate, serves them, and queues training for two teams with Kueue.

This is a personal learning project. It is not affiliated with CERN and is not trigger software.

## Architecture

```
data (hls4ml LHC jets or synthetic)
  → train (NumPy, or PyTorch on CUDA/MPS)
  → fixed-point evaluation and precision scan
  → C++ generation, parity check, latency
  → registry + promotion gate + rollback
  → HTTP service (/predict, /ready, /metrics with input drift)
Kubernetes (kind): Kueue queues for two teams, service deployment
```

## Quick start

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test
make run
make serve
```

Real data: `pip install -r requirements-full.txt`, then `python3 -m trigger run --source openml`.

## Gate

A model is promoted only if signal efficiency (at 10% background acceptance) and accuracy are high enough, fixed-point loses at most 0.02 efficiency, C++ matches Python exactly, p99 is within budget, and it is not worse than production on the same data source. Thresholds are in `trigger/registry.py`.

## Limitations

- Synthetic data is a toy used by tests and CI. Its scores say nothing about physics.
- C++ latency is measured on a general-purpose CPU. It is not FPGA or hls4ml synthesis.
- Kueue runs on a single-node kind cluster with CPU quotas in place of accelerators.
- The registry is file based and single writer. The service has no authentication.
- Drift is computed per replica over a rolling window.

## Results

Measured on a MacBook Pro M3 on 23 December 2026, hls4ml LHC jets, test split.

| Model | Accuracy | Signal efficiency, float | Signal efficiency, fixed <16,6> |
|---|---|---|---|
| NumPy trained | 0.767 | 0.831 | 0.831 |
| PyTorch trained (MPS) | 0.765 | 0.828 | 0.828 |

Signal efficiency is measured at 10% background acceptance.

* C++ matched the Python fixed-point emulation on all 2,000 vectors checked. Latency was about 1.1 µs at p50 and 3.3 µs at p99 on the CPU.
* At 8 bits, validation accuracy of the PyTorch model fell from 0.764 to 0.646.
* PyTorch training throughput on MPS was about 1.86 million samples per second at batch 1024.
* Batch 1 CPU latency at p50: PyTorch 11.6 µs, ONNX Runtime 3.0 µs, ONNX Runtime INT8 4.4 µs. INT8 was slower for this small model, and its accuracy has not been measured.

### Kaggle T4 GPU (23 December 2026, single run)

| Training, batch 1024 | Samples per second |
|---|---|
| fp32 | 613,116 |
| Mixed precision (AMP) | 430,657 |

AMP was slower than fp32 for this small model. Batch 1 latency on the Kaggle CPU at p50: PyTorch 60.2 µs, ONNX Runtime 13.7 µs, ONNX Runtime INT8 23.0 µs. Raw output: `docs/evidence/kaggle_t4.json`.

### Kueue on a local kind cluster (MacBook Pro M3, 23 December 2026)

| Four jobs from one team | Peak running | Time to finish all |
|---|---|---|
| With borrowing | 4 | 24.9 s |
| Without borrowing | 2 | 49.9 s |

Each job includes a fixed 20 second sleep, so this shows queueing behaviour, not training speed. Raw output: `docs/evidence/kueue_queue.json`.

Developed with AI assistance.

## Licence

MIT
