"""Write history separately from maintenance. Neither step reads evaluation labels."""
import argparse
import json
from pathlib import Path

from . import capture, maintain, schema_sql, write_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    write = commands.add_parser("write")
    write.add_argument("snapshot", type=Path)
    write.add_argument("sqls", type=Path, help="JSON map from history ID to original SQL")
    update = commands.add_parser("update")
    update.add_argument("bank", type=Path)
    update.add_argument("snapshot", type=Path)
    update.add_argument("--variant", default="remed")
    for cmd in (write, update):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "write":
        sqls = json.loads(args.sqls.read_text(encoding="utf-8"))
        if not isinstance(sqls, dict) or not all(isinstance(v, str) for v in sqls.values()):
            parser.error("Expected a JSON object with SQL strings as values")
        result = write_history(capture(args.snapshot), sqls)
    else:
        bank = json.loads(args.bank.read_text(encoding="utf-8"))
        pool, audit = maintain(bank, capture(args.snapshot), schema_sql(args.snapshot),
                               variant=args.variant)
        result = {"rewrites": pool, "audit": audit}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
