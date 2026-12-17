#!/usr/bin/env python
"""Results for LUX in a chai database (``chai.persistence.lux``; the contract is data-pipeline's
``docs/ai-artifacts.md``).

    python scripts/lux_results.py setup                 # the lux_results view and the task index
    python scripts/lux_results.py grant lux_reader      # let LUX's user read the view, and only it
    python scripts/lux_results.py summary [--task T]    # rows per task and version, and their state
    python scripts/lux_results.py dump links links.jsonl.gz   # the frozen final dump of a task
    python scripts/lux_results.py reject ID [--comment TEXT]  # LUX drops it at its next pull
    python scripts/lux_results.py retract ID [--agent WHO]    # withdrawn, nothing in its place
    python scripts/lux_results.py correct ID JSON [--agent WHO] [--subject URI]

The database is ``--dsn``, else the ``PG*`` variables (from the environment, then the ``.env`` of
the directory it is run from), else localhost's ``chai``. Mind which server that is: ``setup`` and
``grant`` change it, and so do ``reject``, ``retract`` and ``correct``.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# scripts/ sits outside the package, so put the repository root on the path to import chai
sys.path.insert(0, str(ROOT))

import chai.core  # noqa: E402,F401  (loads the .env, as the engine does)
from chai.persistence import lux  # noqa: E402
from chai.persistence.postgres import postgres_params  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dsn", help="connection string or postgresql:// URL (default: the PG* variables)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="create the lux_results view and the task index (idempotent)")
    grant = sub.add_parser("grant", help="let a role read the lux_results view and nothing else")
    grant.add_argument("role")
    summary = sub.add_parser("summary", help="rows per task and version")
    summary.add_argument("--task")
    dump = sub.add_parser("dump", help="write a task's rows as JSON Lines, as LUX's --read takes them")
    dump.add_argument("task")
    dump.add_argument("file", help="the file to write (.gz to compress it)")
    reject = sub.add_parser("reject", help="flag a result rejected")
    reject.add_argument("id")
    reject.add_argument("--comment")
    retract = sub.add_parser("retract", help="withdraw a result with nothing in its place")
    retract.add_argument("id")
    retract.add_argument("--agent", help="who withdrew it (recorded as metadata.agent)")
    correct = sub.add_parser("correct", help="replace a result's value")
    correct.add_argument("id")
    correct.add_argument("value", help="the new value, as JSON")
    correct.add_argument("--agent", help="who corrected it (recorded as metadata.agent)")
    correct.add_argument("--subject", help="the record the answer is about, when not the original's")
    args = parser.parse_args(argv)

    params = postgres_params({"dsn": args.dsn} if args.dsn else None)
    where = params.get("conninfo") and "the --dsn database" or f"{params['dbname']} on {params['host']}"

    if args.command == "setup":
        print(f"{lux.ensure_lux_view(params)}: ready in {where}")
    elif args.command == "grant":
        lux.grant_lux_reader(args.role, params)
        print(f"{args.role} can read {lux.lux_view_name()} in {where}")
    elif args.command == "summary":
        rows = lux.lux_summary(params, task=args.task)
        if not rows:
            print(f"no LUX results in {where}")
        keys = ("rows", "current", "superseded", "rejected", "failed", "retracted", "no_subject")
        for row in rows:
            print(f"{row['task']} v{row['version']}: " + ", ".join(f"{k} {row[k]:,}" for k in keys if row[k]))
    elif args.command == "dump":
        count = lux.dump_lux_results(args.file, args.task, params)
        print(f"{count:,} rows of {args.task} written to {args.file}")
    else:
        if args.command == "reject":
            new = lux.reject_lux_result(args.id, comment=args.comment, params=params)
        elif args.command == "retract":
            new = lux.retract_lux_result(args.id, agent=args.agent, params=params)
        else:
            try:
                value = json.loads(args.value)
            except ValueError as e:
                parser.error(f"value is not JSON: {e}")
            try:
                new = lux.correct_lux_result(args.id, value, agent=args.agent, subject=args.subject, params=params)
            except ValueError as e:
                print(e, file=sys.stderr)
                return 1
        if new is None:
            print(f"no result {args.id} in {where}", file=sys.stderr)
            return 1
        print(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
