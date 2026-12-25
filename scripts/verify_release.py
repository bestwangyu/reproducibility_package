#!/usr/bin/env python3
"""Offline inventory, receipt and outcome checks. Only --restore writes data."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from zipfile import ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify_reproduction_inputs import verify_inputs

EVIDENCE = ROOT / "evidence"
RUNS = ROOT / "ijpr_runs"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(data):
    return sha(json.dumps(data, sort_keys=True, allow_nan=False).encode())


def safe(name):
    path = PurePosixPath(name)
    check(path.parts and not path.is_absolute() and ".." not in path.parts and
          "\\" not in name and ":" not in name and path.as_posix() == name, name)
    return path


def inventory():
    seen = set()
    for line in (ROOT / "protocol/file_manifest.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        file = ROOT / safe(name)
        check(name not in seen and file.is_file() and sha(file.read_bytes()) == expected,
              "Missing, duplicated or changed: " + name)
        seen.add(name)
    check({"VERSION", "evidence/index.json", "evidence/frozen_test.zip", ".zenodo.json",
           "CITATION.cff", "scripts/verify_release.py"} <= seen, "Incomplete inventory")
    print("PASS inventory:", len(seen), "files plus manifest")
    print("PASS inputs:", verify_inputs())


def verify_prefix(z, name, entry, spec):
    # Reconstruct historical task keys, not machine-specific paths or results.
    original = (EVIDENCE / "original_p06b_receipt.json").read_bytes()
    check(sha(original) == entry["original_receipt_sha256"], "P06B original receipt")
    old = json.loads(original)
    new = json.loads(z.read(name + "/PASS.json"))
    check(old["lock"] == entry["original_lock"] and new["lock"] == entry["portable_lock"]
          and old["summary"] == new["summary"] and old["files"].keys() == new["files"].keys(),
          "P06B receipt mismatch")
    traces = {str(seed): json.loads(z.read(name + "/eval_%s/scenarios_and_references.json" % seed))
              for seed in spec["evaluation_seeds"]}
    count = 0
    for rel, expected in old["files"].items():
        if rel == "protocol.json":
            continue
        data = z.read(name + "/" + rel)
        match = re.fullmatch(r"eval_(\d+)/(\d+)_(\w+)_(\d+).json", rel)
        if match:
            seed, i, method, train = match.groups()
            trace = traces[seed][int(i)]
            tail = [trace["file_name"], int(seed), method, int(train), trace["instance_sha256"]]
            key = digest([new["lock"], *tail])
            payload = json.loads(data)
            check(payload["key"] == key and digest(payload["result"]) == payload["checksum"], rel)
            data = data.replace(key.encode(), digest([old["lock"], *tail]).encode(), 1)
            count += 1
        check(sha(data) == expected, "Historical hash mismatch: " + rel)
    check(count == entry["updated_task_keys"] == 3000, "P06B task count")


def check_run(z, name, entry):
    members = z.namelist()
    check(len(set(members)) == len(members) == entry["files"], name)
    for m in members:
        check(safe(m).parts[0] == name, m)
    receipts = {p for p in members if p.endswith("/PASS.json")}
    check(len(receipts) == entry["receipts"], "Missing receipt: " + name)
    covered = receipts.copy()
    protocol = name + "/protocol.json"
    if protocol in members:
        covered.add(protocol)
        spec = json.loads(z.read(protocol))
        recorded = spec.pop("lock", None)
        lock = digest(spec)
        check(recorded is None or recorded == lock, protocol)
        if name == "mac_01":
            for path, h in spec["sha256"].items():
                check(sha((ROOT / safe(path)).read_bytes()) == h, "Historical input: " + path)
        if name.startswith("p06b_"):
            verify_prefix(z, name, entry, spec)
    else:
        check(name.startswith("p06a_"), "Missing protocol")
        lock = None
    for receipt in receipts:
        marker = json.loads(z.read(receipt))
        check(marker.get("lock") == lock, receipt)
        files = marker.get("files", marker.get("outputs"))
        for path, h in files.items():
            member = (PurePosixPath(receipt).parent / safe(path)).as_posix()
            check(sha(z.read(member)) == h, member)
            covered.add(member)
    check(set(members) == covered, "Unlisted outputs in " + name)


def restore_files(z, target, name):
    for member in z.namelist():
        rel = safe(member)
        check(rel.parts[0] == name, member)
        p = target / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as file:
            file.write(z.read(member))


def rows(z, name):
    return csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))


def compare():
    with (ROOT / "results/independent_test/aggregate.csv").open(newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["method"] == "Main_Best_of_20")
    values = (round(float(row["makespan_mean"]), 4), round(float(row["stability_cost_mean"]), 4),
              round(100 * float(row["budget_met_rate"]), 2))
    check(values == (116.2381, 1.4892, 91.78), "Frozen test")
    print("PASS frozen test (makespan, cost, hit %):", values)
    with ZipFile(EVIDENCE / "p07_01.zip") as z:
        methods = {r["method"]: r for r in rows(z, "p07_01/formal/analysis/p07b/summary.csv")}
        for key, expected in [("shift", (146.5579, 0.4696, 99.67)),
                              ("shift19", (146.4370, 1.1318, 89.44))]:
            r = methods[key]
            observed = tuple(round(float(r[k]), n) for k, n in
                             [("makespan", 4), ("stability_cost", 4), ("hit_pct", 2)])
            check(observed == expected and int(r["instances"]) == 100, key)
            print("PASS online", key, observed)
    with ZipFile(EVIDENCE / "p06a_online_diagnostic_04.zip") as z:
        total = graph = changed = 0
        for r in rows(z, "p06a_online_diagnostic_04/decision_diagnostic.csv"):
            if r["method"] == "shift19":
                total += 1
                if r["source"] == "graph":
                    graph += 1
                    changed += int(r["same_execution_prefix"]) == 0
        check((total, graph, changed) == (14733, 7051, 2092), "Online diagnostics")
        print("PASS decisions / graph selections / changed prefixes:", total, graph, changed)


def verify(target=None):
    inventory()
    index = json.loads((EVIDENCE / "index.json").read_text())
    check(len(index) == 8 and sum(x["receipts"] for x in index.values()) == 22, "Run index")
    for name, entry in index.items():
        archive = EVIDENCE / safe(name + ".zip")
        check(sha(archive.read_bytes()) == entry["sha256"], name)
        with ZipFile(archive) as z:
            check_run(z, name, entry)
            if target:
                restore_files(z, target, name)
        print("PASS", name, entry["files"], "files")
    with ZipFile(EVIDENCE / "frozen_test.zip") as z:
        cells = {safe(m).parent for m in z.namelist()}
        check(len(cells) == 21 and len(z.namelist()) == 63 and z.testzip() is None,
              "Frozen test cells")
        if target:
            restore_files(z, target, "frozen_test")
    compare()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true", help="Also restore to a new ijpr_runs/")
    if parser.parse_args().restore:
        if RUNS.exists() or RUNS.is_symlink():
            parser.error("ijpr_runs already exists; use another fresh copy")
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            new = Path(tmp) / "ijpr_runs"
            verify(new)
            if RUNS.exists() or RUNS.is_symlink():
                parser.error("ijpr_runs appeared during verification")
            new.rename(RUNS)
        print("Restored to", RUNS)
    else:
        verify()
    print("PASS release v1.1.0")
