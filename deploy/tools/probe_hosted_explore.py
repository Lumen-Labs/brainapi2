"""Measure an explicitly selected hosted staging Explore route at a fixed rate."""

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    # A redirect could send the staging authorization header to another host.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="HTTPS staging Explore summary URL")
    parser.add_argument("--rate", type=float, default=5, help="Requests per second")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--parallel", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=25)
    args = parser.parse_args()
    target = urlsplit(args.url)
    if target.scheme != "https" or not target.hostname or target.username is not None:
        parser.error("Use an HTTPS staging URL without embedded credentials")
    if os.environ.get("EXPLORE_STAGING_HOST") != target.hostname:
        parser.error("EXPLORE_STAGING_HOST must match the selected staging hostname")
    if args.samples < 1 or args.parallel < 1 or not all(
        math.isfinite(x) and x > 0 for x in (args.rate, args.timeout)
    ):
        parser.error("Rate, sample count, parallelism, and timeout must be positive")

    auth = os.environ.get("EXPLORE_STAGING_AUTHORIZATION")
    headers = {"Accept": "application/json"}
    if auth:
        headers["Authorization"] = auth
    cookie = os.environ.get("EXPLORE_STAGING_COOKIE")
    if cookie:
        headers["Cookie"] = cookie

    def request():
        start = time.monotonic()
        try:
            with build_opener(NoRedirect()).open(Request(args.url, headers=headers), timeout=args.timeout) as response:
                status = str(response.status)
                response.read()
        except HTTPError as exc:
            status = str(exc.code)
            exc.close()
        except TimeoutError:
            status = "timeout"
        except (URLError, OSError):
            status = "transport_error"
        return status, (time.monotonic() - start) * 1000

    results = []
    inflight = set()
    missed = 0
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        epoch = time.monotonic()
        for index in range(args.samples):
            due = epoch + index / args.rate
            time.sleep(max(0, due - time.monotonic()))
            done = {future for future in inflight if future.done()}
            results.extend(future.result() for future in done)
            inflight -= done
            if len(inflight) >= args.parallel or time.monotonic() - due >= 1 / args.rate:
                missed += 1
                continue
            inflight.add(executor.submit(request))
        results.extend(future.result() for future in inflight)

    durations = sorted(ms for status, ms in results if status.startswith("2"))
    stats = {"scheduled": args.samples, "missed": missed, "status": Counter(s for s, _ in results)}
    for percentile in (95, 99):
        stats[f"p{percentile}_ms"] = (
            round(durations[math.ceil(len(durations) * percentile / 100) - 1], 2)
            if durations else None
        )
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
