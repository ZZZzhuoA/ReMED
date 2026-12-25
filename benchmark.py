"""Build BIRD Train candidates or verify the frozen BIRD Dev diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "configs/bird.json").read_text(encoding="utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(folder):
    freeze = read(folder / "frozen_events.json")
    index = read(folder / "index.json")
    if set(freeze["events"]) != set(index):
        raise ValueError("Incomplete selection manifest")
    kept = {k: v for k, v in freeze["events"].items() if v["retained"]}
    specs = {k: index[k] for k in kept}
    digest = hashlib.sha256(json.dumps(specs, sort_keys=True).encode()).hexdigest()
    actual = dict(candidates=len(index), events=len(kept), pairs=sum(v["eval"] for v in kept.values()),
                  at_risk=sum(v["harm"] for v in kept.values()), retained_specs_sha256=digest)
    if digest != freeze["retained_specs_sha256"] or actual != CONFIG["dev_diagnostic"]:
        raise ValueError(f"Rebuilt events differ from the paper: {actual}")
    print("\n".join(sorted(kept)))


def build(args):
    dbs = {item["db_id"] for item in read(args.bird / "train.json")}
    ordered = sorted(dbs, key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    split = CONFIG["train_split"]
    development, holdout = ordered[:split["development"]], ordered[split["development"]:]
    if (len(dbs) != split["total"] or len(holdout) != split["holdout"]
            or set(holdout) != set(CONFIG["candidate_holdout"])):
        raise ValueError("BIRD Train candidate split differs from configs/bird.json")
    ids = development if args.split == "development" else holdout
    if args.db:
        if args.db not in ids:
            raise ValueError(f"Database outside the {args.split} split")
        ids = [args.db]
    options = []
    for option, value in CONFIG["generation"].items():
        options += ["--" + option.replace("_", "-"), str(value)]
    for db in ids:
        out = args.out / db
        if out.exists():
            raise FileExistsError(f"Use a fresh output location for {db}")
        command = [sys.executable, str(ROOT / "experiments/build_chains.py"),
                   "--bird", str(args.bird), "--dbs", db, "--out", str(out)]
        subprocess.run(command + options, check=True)
        if args.split == "holdout":
            expected = read(ROOT / "configs/holdout_snapshots.json")
            missing = [cid for cid in expected if cid.split("__")[0] == db
                       and not (out / "chains" / cid / "spec.json").is_file()]
            if missing:
                raise ValueError(f"Missing frozen candidates {missing}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    dev = sub.add_parser("verify-dev")
    dev.add_argument("--events", type=Path, required=True)
    chains = sub.add_parser("train")
    chains.add_argument("--bird", type=Path, required=True)
    chains.add_argument("--out", type=Path, required=True)
    chains.add_argument("--split", choices=["development", "holdout"], required=True)
    chains.add_argument("--db", help="Limit construction to one named database")
    args = p.parse_args()
    if args.action == "verify-dev":
        verify(args.events)
    else:
        build(args)
