"""One host-side preflight. Never calls a model or persists task inputs."""

from engine.api import LIB, NAMES, compose, fingerprint, norm
from engine.graph import GRAPH

POLICY = "hybrid-7.0.0"
CAP = 8


def prepare(task, context=""):
    """Public call. Only 'guide' should be included as working guidance for the model."""
    p = compose(task, context)
    route = p["route"]
    cue_cards = [c for c in p["cards"] if c["matched"]]
    triggers = []
    if route:
        if len(p["cards"]) > CAP:
            triggers.append("over_budget")
        if len(cue_cards) >= 3:
            triggers.append("multiple_methods")
        if not cue_cards:
            triggers.append("weak_match")
    lane = "abstain" if not route else ("graph" if triggers else "adaptive")
    trace = {
        "lane": lane,
        "triggers": triggers,
        "initial": [c["key"] for c in p["cards"]],
        "policy": POLICY,
        "graph_version": GRAPH.version,
        "candidate_count": len(p["cards"]),
    }
    if lane == "graph":
        # Feed matches from the cheap pass into the scoped v6 dependency traversal.
        seeds = [{"id": c["key"]} for c in sorted(cue_cards, key=lambda c: -len(c["matched"]))]
        q = norm(task) + " " + norm(context)
        g = GRAPH.select(route, q[:40000], seeds, limit=CAP)
        trace.update(paths=g["paths"], seeds=g["seed_ids"])

        def card(k):
            a = GRAPH.cards[route, k]
            return {"key": k, "owner": a["owner"], "phase": a["phase"], "text": a["body"]}

        p["cards"] = [card(k) for k in g["ids"]]
        p["brains"] = list(dict.fromkeys(NAMES[c["owner"]] for c in p["cards"]))
        # Preserve the identical v5 preamble and headings. No new method text.
        p["guide"] = (
            p["guide"].splitlines()[0]
            + "\n"
            + "\n".join(
                f"{c['phase'].title()} · {NAMES[c['owner']]} — {c['text']}" for c in p["cards"]
            )
        )
    trace["omitted"] = [k for k in trace["initial"] if k not in {c["key"] for c in p["cards"]}]
    p.update(
        mode="hybrid",
        release=POLICY,
        trace=trace,
        binding=fingerprint([POLICY, LIB, p["binding"], trace, p["cards"]]),
    )
    return p
