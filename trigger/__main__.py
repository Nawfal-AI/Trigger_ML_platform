import argparse
import json

from . import pipeline
from .registry import Registry


def main():
    ap = argparse.ArgumentParser(prog="trigger")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the whole pipeline")
    r.add_argument("--source", choices=["synthetic", "openml"], default="synthetic")
    r.add_argument("--epochs", type=int, default=15)
    r.add_argument("--weights", help="use weights trained elsewhere (.npz)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="artifacts")
    r.add_argument("--registry", default="registry")
    s = sub.add_parser("serve", help="serve the production model")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--registry", default="registry")
    s.add_argument("--data", default="artifacts/data.npz")
    b = sub.add_parser("rollback")
    b.add_argument("--registry", default="registry")
    a = vars(ap.parse_args())
    cmd = a.pop("cmd")
    if cmd == "run":
        print(json.dumps(pipeline.run(**a), indent=2))
    elif cmd == "rollback":
        print("production is now", Registry(a["registry"]).rollback())
    else:
        from .serve import Service, make_server
        svc = Service(a["registry"], a["data"])
        print(f"serving {svc.version} on {a['host']}:{a['port']}")
        make_server(svc, a["host"], a["port"]).serve_forever()


main()
