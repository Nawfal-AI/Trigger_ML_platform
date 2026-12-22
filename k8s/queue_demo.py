"""Submit 4 training jobs for one team, with and without quota borrowing."""
import json
import subprocess
import time

NS = "team-atlas"


def kubectl(*args, stdin=None):
    return subprocess.run(["kubectl", *args], input=stdin, check=True,
                          capture_output=True, text=True).stdout


def job(name):
    return {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": name, "namespace": NS,
                     "labels": {"kueue.x-k8s.io/queue-name": "training"}},
        "spec": {"suspend": True, "backoffLimit": 0, "template": {"spec": {
            "restartPolicy": "Never",
            "containers": [{
                "name": "train", "image": "trigger:dev", "imagePullPolicy": "Never",
                # The sleep makes queueing visible; the training itself is short.
                "command": ["sh", "-c", "python -m trigger run --epochs 3 "
                            "--out /tmp/a --registry /tmp/r && sleep 20"],
                "resources": {"requests": {"cpu": "500m", "memory": "384Mi"},
                              "limits": {"memory": "768Mi"}},
            }]}}},
    }


def scenario(label, borrowing):
    patch = [{"op": "replace",
              "path": "/spec/resourceGroups/0/flavors/0/resources/0/borrowingLimit",
              "value": borrowing}]
    kubectl("patch", "clusterqueue", "atlas", "--type=json", "-p", json.dumps(patch))
    kubectl("delete", "jobs", "--all", "-n", NS, "--wait")
    start, peak = time.time(), 0
    for i in range(4):
        kubectl("apply", "-f", "-", stdin=json.dumps(job(f"{label}-{i}")))
    while True:
        items = json.loads(kubectl("get", "jobs", "-n", NS, "-o", "json"))["items"]
        peak = max(peak, sum(j["status"].get("active", 0) for j in items))
        if any(j["status"].get("failed") for j in items):
            raise SystemExit("a job failed; see: kubectl logs -n team-atlas job/<name>")
        if sum(j["status"].get("succeeded", 0) for j in items) == 4:
            return {"peak_running": peak, "makespan_s": round(time.time() - start, 1)}
        if time.time() - start > 600:
            raise SystemExit("timed out; see: kubectl get workloads -n team-atlas")
        time.sleep(2)


if __name__ == "__main__":
    result = {"borrowing": scenario("borrow", "1"),
              "no_borrowing": scenario("fixed", "0")}
    print(json.dumps(result, indent=2))
    with open("queue_results.json", "w") as f:
        json.dump(result, f, indent=2)
    if result["borrowing"]["peak_running"] <= result["no_borrowing"]["peak_running"]:
        raise SystemExit("borrowing did not raise concurrency")
