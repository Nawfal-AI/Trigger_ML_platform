"""Generate dependency-free C++ for the fixed-point model and check parity."""
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .quantize import forward_fixed, frac_bits, to_fixed

MAIN = r'''
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
static int64_t sat(int64_t v) { return std::min(std::max(v, -LIM), LIM - 1); }
static void infer(const double* in, int64_t* out) {
  int64_t a[MAXW], b[MAXW];
  for (int i = 0; i < SIZES[0]; ++i)
    a[i] = sat((int64_t)std::floor(in[i] * (double)(1LL << F)));
  for (int l = 0; l < LAYERS; ++l) {
    const int ni = SIZES[l], no = SIZES[l + 1];
    for (int o = 0; o < no; ++o) {
      int64_t acc = BIAS[l][o] * (1LL << F);
      for (int i = 0; i < ni; ++i) acc += a[i] * WEIGHT[l][i * no + o];
      int64_t v = sat(acc >> F);
      b[o] = (l < LAYERS - 1 && v < 0) ? 0 : v;
    }
    for (int o = 0; o < no; ++o) a[o] = b[o];
  }
  for (int o = 0; o < SIZES[LAYERS]; ++o) out[o] = a[o];
}
int main() {
  std::vector<double> in(SIZES[0]), ns;
  int64_t out[MAXW];
  while (true) {
    for (auto& v : in) if (std::scanf("%lf", &v) != 1) goto done;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 100; ++r) {
      infer(in.data(), out);
      asm volatile("" : : "r"(out) : "memory");
    }
    auto t1 = std::chrono::steady_clock::now();
    ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / 100);
    for (int o = 0; o < SIZES[LAYERS]; ++o) std::printf("%lld ", (long long)out[o]);
    std::printf("\n");
  }
done:
  std::sort(ns.begin(), ns.end());
  if (!ns.empty())
    std::fprintf(stderr, "%f %f\n", ns[ns.size() / 2], ns[ns.size() * 99 / 100]);
}
'''


def emit(params, path, width=16, integer=6):
    def arr(name, a):
        vals = ",".join(str(v) for v in to_fixed(a, width, integer).ravel())
        return f"static const int64_t {name}[] = {{{vals}}};\n"

    n = len(params)
    sizes = [params[0][0].shape[0]] + [w.shape[1] for w, _ in params]
    src = "#include <cstdint>\n"
    src += f"static const int F = {frac_bits(width, integer)};\n"
    src += f"static const int64_t LIM = {1 << (width - 1)};\n"
    src += f"static const int LAYERS = {n};\nstatic const int MAXW = {max(sizes)};\n"
    src += f"static const int SIZES[] = {{{','.join(map(str, sizes))}}};\n"
    for i, (w, b) in enumerate(params):
        src += arr(f"W{i}", w) + arr(f"B{i}", b)
    src += f"static const int64_t* WEIGHT[] = {{{','.join(f'W{i}' for i in range(n))}}};\n"
    src += f"static const int64_t* BIAS[] = {{{','.join(f'B{i}' for i in range(n))}}};\n"
    Path(path).write_text(src + MAIN)


def verify(params, x, out_dir, width=16, integer=6):
    """Compile, run, and compare every output integer with the Python emulation."""
    cxx = shutil.which("c++") or shutil.which("g++")
    if not cxx:
        raise RuntimeError("no C++ compiler found")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src, exe = out_dir / "model.cpp", (out_dir / "model_bin").resolve()
    emit(params, src, width, integer)
    subprocess.run([cxx, "-O3", "-std=c++17", str(src), "-o", str(exe)], check=True)
    text = "\n".join(" ".join(repr(float(v)) for v in row) for row in x)
    res = subprocess.run([str(exe)], input=text, capture_output=True,
                         text=True, check=True)
    got = np.array([r.split() for r in res.stdout.strip().splitlines()], dtype=np.int64)
    p50, p99 = map(float, res.stderr.split())
    mismatches = int((got != forward_fixed(params, x, width, integer)).sum())
    return {"vectors": len(x), "mismatches": mismatches,
            "latency_p50_ns": p50, "latency_p99_ns": p99}
