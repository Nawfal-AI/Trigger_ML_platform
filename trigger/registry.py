"""File-based model registry with a promotion gate and rollback."""
import json
import shutil
from pathlib import Path

GATE = {"min_signal_efficiency": 0.50, "min_accuracy": 0.50,
        "max_quantisation_loss": 0.02, "max_cpp_p99_ns": 50000,
        "max_regression": 0.01}


def _read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


class Registry:
    def __init__(self, root="registry"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = self.root / "production.json"

    def history(self):
        return _read(self.state, {"history": []})["history"]

    def production(self):
        h = self.history()
        return h[-1] if h else None

    def metadata(self, version):
        return _read(self.root / version / "meta.json", {})

    def model_path(self, version):
        return self.root / version / "model.npz"

    def register(self, model_file, meta):
        n = 1 + max((int(p.name[1:]) for p in self.root.glob("v*")), default=0)
        version = f"v{n}"
        (self.root / version).mkdir()
        shutil.copy(model_file, self.model_path(version))
        (self.root / version / "meta.json").write_text(json.dumps(meta, indent=2))
        return version

    def check(self, meta, limits=GATE):
        fails = []
        eff = meta["fixed"]["signal_efficiency"]
        if eff < limits["min_signal_efficiency"]:
            fails.append("signal efficiency too low")
        if meta["fixed"]["accuracy"] < limits["min_accuracy"]:
            fails.append("accuracy too low")
        if meta["float"]["signal_efficiency"] - eff > limits["max_quantisation_loss"]:
            fails.append("quantisation loses too much efficiency")
        if meta["cpp"]["mismatches"]:
            fails.append("C++ and Python outputs differ")
        if meta["cpp"]["latency_p99_ns"] > limits["max_cpp_p99_ns"]:
            fails.append("latency over budget")
        prod = self.production()
        if prod:
            old = self.metadata(prod)
            if old["source"] == meta["source"] and \
                    old["fixed"]["signal_efficiency"] - eff > limits["max_regression"]:
                fails.append(f"worse than production {prod}")
        return fails

    def promote(self, version):
        fails = self.check(self.metadata(version))
        if not fails:
            self.state.write_text(json.dumps({"history": self.history() + [version]}))
        return fails

    def rollback(self):
        h = self.history()
        if len(h) < 2:
            raise ValueError("nothing to roll back to")
        self.state.write_text(json.dumps({"history": h[:-1]}))
        return h[-2]
