"""Train with PyTorch (CUDA, MPS or CPU), time it, export ONNX, benchmark runtimes.

Run from the repository root:  python -m gpu.train_torch --source openml
The weights go to <out>/torch_weights.npz, so the same gate judges them:
python -m trigger run --source openml --weights <out>/torch_weights.npz
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from trigger import data, model


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def build():
    layers = []
    for i, o in zip(model.SIZES[:-1], model.SIZES[1:]):
        layers += [nn.Linear(i, o), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def train(x, y, device, amp, epochs, batch):
    torch.manual_seed(0)
    net = build().to(device)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    times = []
    for _ in range(epochs):
        sync(device)
        start = time.perf_counter()
        for j in torch.randperm(len(y), device=device).split(batch):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                loss = nn.functional.cross_entropy(net(x[j]), y[j])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sync(device)
        times.append(time.perf_counter() - start)
    steady = times[1:] or times  # first epoch includes warm-up
    return net.cpu().eval(), len(y) / float(np.median(steady))


def latency(fn, n=2000):
    for _ in range(100):
        fn()
    t = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        t.append((time.perf_counter() - start) * 1e6)
    return {"p50_us": float(np.percentile(t, 50)), "p99_us": float(np.percentile(t, 99))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "openml"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--out", default="artifacts_gpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    d = data.prepare(a.source)
    report = {"device": device, "source": a.source, "batch": a.batch,
              "torch": torch.__version__, "training": {}}
    for amp in ([False, True] if device == "cuda" else [False]):
        net, rate = train(d["x_train"], d["y_train"], device, amp, a.epochs, a.batch)
        report["training"]["amp" if amp else "fp32"] = {"samples_per_s": round(rate)}
    model.save([(m.weight.detach().numpy().T.astype(np.float64),
                 m.bias.detach().numpy().astype(np.float64))
                for m in net if isinstance(m, nn.Linear)], out / "torch_weights.npz")

    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    x = d["x_test"][:1].astype(np.float32)
    tx = torch.from_numpy(x)
    fp32, int8 = out / "model.onnx", out / "model_int8.onnx"
    torch.onnx.export(net, tx, str(fp32), input_names=["x"], dynamo=False,
                      dynamic_axes={"x": {0: "n"}})
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    torch.set_num_threads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    with torch.inference_mode():
        report["batch1_cpu_latency"] = {"torch": latency(lambda: net(tx))}
    for name, path in (("onnx_fp32", fp32), ("onnx_int8", int8)):
        s = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        report["batch1_cpu_latency"][name] = latency(lambda: s.run(None, {"x": x}))
    (out / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
