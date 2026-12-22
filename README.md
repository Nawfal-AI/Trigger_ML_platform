# trigger-ml-platform

A small ML platform for low-latency event selection, inspired by LHC trigger systems. It classifies jets (gluon, quark, W, Z, top), verifies a fixed-point C++ version bit for bit, promotes models through a gate, serves them, and queues training for two teams with Kueue.

This is a personal learning project. It is not affiliated with CERN and is not trigger software.

## Architecture

```
data (hls4ml LHC jets or synthetic)
  -> train (NumPy, or PyTorch on CUDA/MPS)
  -> fixed-point evaluation and precision scan
  -> C++ generation, parity check, latency
  -> registry + promotion gate + rollback
  -> HTTP service (/predict, /ready, /metrics with input drift)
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

Add your own measurements here, with the machine and date for each.

Developed with AI assistance.

## Licence

MIT
