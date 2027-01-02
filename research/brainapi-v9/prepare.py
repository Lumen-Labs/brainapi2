"""Write task guidance to stdout. Pipe in JSON to keep private text out of shell history."""

import argparse
import json
import sys

from engine.hybrid import prepare

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--explain", action="store_true", help="Return the complete structured packet")
    args = cli.parse_args()
    payload = json.load(sys.stdin)
    p = prepare(payload["task"], payload.get("context", ""))
    print(json.dumps(p, ensure_ascii=False, indent=2) if args.explain else p["guide"])
