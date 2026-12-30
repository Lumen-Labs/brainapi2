"""Small typed dependency graph compiled exclusively from the pre-existing v5 catalogue."""

from collections import defaultdict, deque
from dataclasses import dataclass

from engine.api import CORE, DIRECTORY, LINKS, NAMES, TECH, fingerprint, norm, stem


@dataclass(frozen=True)
class Edge:
    dst: str
    kind: str
    cues: str = ""


class TaskGraph:
    def __init__(self):
        self.adj = defaultdict(list)
        self.cards = {}
        self.corpora = {}
        for slug, (label, aliases, required) in DIRECTORY.items():
            items = []

            def add(key, owner, phase, body, slug=slug, items=items):
                item = {
                    "id": key,
                    "owner": owner,
                    "phase": phase,
                    "body": body,
                    "text": f"{NAMES[owner]} / {phase}\n{body}",
                }
                self.cards[slug, key] = item
                items.append({"id": key, "text": item["text"]})

            add(slug, slug, "plan", CORE[slug])

            def edge(src, dst, kind, cues="", slug=slug):
                self.adj[slug, src].append(Edge(dst, kind, cues))

            for n in required:
                edge(slug, n, "requires")
            for n, cues in LINKS.get(slug, {}).items():
                edge(slug, n, "supports", cues)
            for i, (owner, phase, cues, body) in enumerate(TECH.get(slug, []), 1):
                key = f"{slug}.{i}"
                add(key, owner, phase, body)
                edge(
                    slug,
                    key,
                    "check" if phase == "check" else ("applies" if cues else "requires"),
                    cues,
                )
                if owner != slug:
                    edge(key, owner, "requires")
            for n in dict.fromkeys(
                required + list(LINKS.get(slug, {})) + [row[0] for row in TECH.get(slug, [])]
            ):
                if n != slug:
                    add(n, n, "make", CORE[n])
            self.corpora[slug] = items
        self.version = fingerprint(
            [self.corpora, [(list(k), [vars(e) for e in v]) for k, v in self.adj.items()]]
        )

    def select(self, slug, query, hits, limit=8):
        if slug not in self.corpora or not 1 <= limit <= 8:
            raise ValueError("scope or limit")
        seeds = list(dict.fromkeys(h["id"] for h in hits if (slug, h["id"]) in self.cards))
        words = {stem(w) for w in norm(query).split()}

        def matches(edge):
            return sorted({w for w in edge.cues.split() if stem(w) in words})

        def closure(keys):
            queue = deque(keys)
            done = {}
            while queue:
                node = queue.popleft()
                if node in done:
                    continue
                done[node] = 1
                for e in self.adj.get((slug, node), []):
                    if e.kind in ("requires", "check"):
                        queue.append(e.dst)
            return list(done)

        result = closure([slug])
        if len(result) > limit:
            raise ValueError("limit cannot fit mandatory methods")
        paths = [{"key": k, "reason": "workflow" if k == slug else "required"} for k in result]
        candidates = []
        for e in self.adj[slug, slug]:
            found = matches(e)
            if found:
                candidates.append((e.dst, e.kind, found))
        candidates.sort(key=lambda t: (t[0] not in seeds, -len(t[2]), t[1] != "applies", t[0]))
        candidates.extend((k, "passage", []) for k in seeds)
        for key, kind, cues in candidates:
            add = [k for k in closure([key]) if k not in result]
            if not add or len(result) + len(add) > limit:
                continue
            for k in add:
                paths.append(
                    {"key": k, "reason": kind if k == key else "requires", "via": key, "cues": cues}
                )
            result.extend(add)
        phases = ["plan", "make", "deliver", "check"]
        result.sort(key=lambda k: phases.index(self.cards[slug, k]["phase"]))
        return {
            "ids": result,
            "paths": paths,
            "seed_ids": seeds,
            "version": self.version,
            "passages": [{"id": k, "text": self.cards[slug, k]["text"]} for k in result],
        }


GRAPH = TaskGraph()
