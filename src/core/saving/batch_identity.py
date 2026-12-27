"""Pure, deterministic entity resolution for one staged run.

Published and recent representatives are read-only seeds, never requests to
merge old nodes. The caller owns I/O, including the optional adjudicator.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from urllib.parse import urlsplit
from zlib import crc32

import numpy as np

from src.core.saving.identity import stable_node_id
from src.utils.dates import parse_date_string

_FAMILIES = {
    "ORG": "org organization organisation company firm business corporation agency authority institution university team association airline department government",
    "PERSON": "person people individual human employee pilot author",
    "PLACE": "place location city country region airport state address facility",
    "CONCEPT": "concept idea topic category technology process procedure",
    "REGULATION": "regulation law statute rule code legislation directive regulation_section citation",
    "DOCUMENT": "document publication article book report form manual paper",
    "EVENT": "event incident occurrence meeting",
    "OTHER": "other",
}
_FAMILY = {t: f for f, types in _FAMILIES.items() for t in types.split()}
_SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "ltd",
    "limited",
    "llc",
    "llp",
    "plc",
    "gmbh",
    "spa",
    "srl",
    "sa",
    "ag",
    "bv",
    "co",
    "company",
}
_CFR = re.compile(
    r"\b(\d{1,3})\s*c\.?f\.?r\.?\s*(?:(?:§|section|part)\s*)?(\d{1,5}(?:\.\d+)*(?:\(\w+\))*)",
    re.IGNORECASE,
)
_FORM = re.compile(r"\bform\s+(?:no\.?\s*)?([a-z]{0,5}[- ]?\d[\w-]*)\b", re.IGNORECASE)
_DOI = re.compile(r"\b10\.\d{4,9}/[^\s<>]+", re.IGNORECASE)
_DOMAIN = re.compile(r"(?:[a-z0-9-]+\.)+[a-z]{2,63}", re.IGNORECASE)
_KINDS = ("doi", "cfr", "form", "email", "url", "domain")


def type_family(value: str) -> str:
    return _FAMILY.get(str(value).strip().casefold(), "OTHER")


def normalize_name(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).casefold()
    # Keep dotted initialisms together, including legal forms like S.r.l.
    text = text.translate(str.maketrans("", "", ".'’‘\"“”"))
    tokens = re.findall(r"[^\W_]+", text)
    if len(tokens) > 1 and tokens[0] in {"the", "a", "an"}:
        tokens.pop(0)
    while len(tokens) > 1 and tokens[-1] in _SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def _identifier(kind, value):
    value = unicodedata.normalize("NFKC", str(value)).strip()
    if not value:
        return None
    kind = str(kind).lower()
    if match := _DOI.search(value):
        return "doi:" + match[0].lower().rstrip(".,;")
    if match := _CFR.search(value):
        return f"cfr:{match[1]}:{match[2].lower()}"
    if match := _FORM.search(value):
        kind, value = "form", match[1]
    if kind in {"form", "form_number"}:
        return "form:" + re.sub(r"[\s-]", "", value.lower())
    if kind == "email" or re.fullmatch(r"[^\s@/]+@[^\s@/]+", value):
        return "email:" + value.casefold()
    if (
        kind in {"url", "domain", "website"}
        or value.lower().startswith(("http://", "https://"))
        or _DOMAIN.fullmatch(value)
    ):
        try:
            url = urlsplit(value if "://" in value else "//" + value)
            host = (url.hostname or "").removeprefix("www.").rstrip(".")
            if not host or url.username or url.password:
                return None
            if url.port and url.port not in (80, 443):
                host += f":{url.port}"
        except ValueError:
            return None
        path = url.path.rstrip("/")
        if url.query:
            path += "?" + url.query
        return "url:" + host + path if path else "domain:" + host
    if kind:
        return f"{kind}:{value.casefold()}"
    return None


def strong_ids(mention: dict) -> list[str]:
    """Only take IDs from the entity itself, never from incidental prose."""
    props = mention.get("properties") or {}
    raw = mention.get("strong_ids") or props.get("strong_ids") or []
    ids = {_identifier("", mention.get("surface") or mention.get("name") or "")}
    for key in (*_KINDS, "website", "form_number", "citation"):
        if value := mention.get(key) or props.get(key):
            ids.add(_identifier(key, value))
    if isinstance(raw, dict):
        raw = list(raw.items())
    elif isinstance(raw, str):
        raw = [raw]
    for item in raw:
        if isinstance(item, dict):
            kind, value = item.get("kind"), item.get("value")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            kind, value = item
        else:
            kind, sep, value = str(item).partition(":")
            if not sep or kind in {"http", "https"}:
                kind, value = "", item
        if value:
            ids.add(_identifier(kind or "", value))
    ids.discard(None)
    return sorted(ids)


def _time(value):
    text = str(value or "").strip()
    dt = parse_date_string(text)
    return dt.isoformat() if dt else text


def _key(name, family, ids, when):
    if ids:
        kind, value = ids[0].split(":", 1)
        material = f"{family}|{kind}|{value}"
    else:
        material = f"{normalize_name(name) or name.casefold()}|{family}"
    if family == "EVENT":
        material += "|" + when
    return hashlib.sha256(material.encode()).hexdigest()


def canonical_key(mention: dict) -> str:
    name = mention.get("surface") or mention.get("name") or ""
    family = type_family(mention.get("type") or (mention.get("labels") or ["OTHER"])[0])
    return _key(name, family, strong_ids(mention), _time(mention.get("happened_at")))


def _record(item, published=False):
    name = (item.get("surface") or item.get("name") or "").strip()
    if not name:
        raise ValueError("A batch mention needs a non-empty name")
    props = item.get("properties") or {}
    typ = item.get("type") or (item.get("labels") or ["OTHER"])[0]
    family = type_family(typ)
    when = _time(item.get("happened_at")) if family == "EVENT" else ""
    ids = strong_ids(item)
    aliases = item.get("aliases") or props.get("aliases") or []
    aliases = {aliases} if isinstance(aliases, str) else set(aliases)
    normalized = {normalize_name(n) for n in {name, *aliases}}
    normalized.update(item.get("aliases_norm") or props.get("aliases_norm") or [])
    key = _key(name, family, ids, when)
    if published:
        key = item.get("ckey") or props.get("ckey") or key
    return {
        "id": str(item["uuid"] if published else item["mention_id"]),
        "published": published,
        "source_uuid": str(item.get("source_uuid") or ""),
        "hit_for": item.get("hit_for") or [],
        "name": name,
        "type": typ,
        "family": family,
        "labels": sorted(set(item.get("labels") or [typ])),
        "description": item.get("description") or "",
        "ids": set(ids),
        "aliases": aliases,
        "normalized": normalized - {""},
        "ckey": key,
        "when": when,
        "happened_at": item.get("happened_at"),
        "name_embedding": item.get("name_embedding") or [],
    }


class _Components:
    """Guard each union *before* linking: A~B and B~C cannot evade A!~C."""

    def __init__(self, rows):
        self.rows = rows
        self.parent = list(range(len(rows)))
        self.members = [{i} for i in self.parent]
        self.ids = [r["ids"].copy() for r in rows]
        self.denied = [set() for _ in rows]
        self.evidence = {}

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def compatible(self, i, j):
        a, b = self.rows[i], self.rows[j]
        if i == j or (a["published"] and b["published"]):
            return False
        if (a["family"], a["when"]) != (b["family"], b["when"]):
            return False
        if self.ids[i] and self.ids[j] and self.ids[i] != self.ids[j]:
            return False
        return self.denied[i].isdisjoint(self.members[j])

    def reject(self, i, j):
        self.denied[i].add(j)
        self.denied[j].add(i)

    def join(self, i, j, method, score, model=None):
        i, j = sorted((self.find(i), self.find(j)))
        if not self.compatible(i, j):
            return False
        # Rows sort published first, then smallest canonical key and stable ties.
        self.parent[j] = i
        self.ids[i].update(self.ids[j])
        self.members[i].update(self.members[j])
        self.denied[i].update(self.denied[j])
        self.evidence[j] = (method, score, model)
        return True

    def profile(self, i):
        def details(k):
            row = self.rows[k]
            return {
                "name": row["name"][:200],
                "type": row["type"][:80],
                "description": row["description"][:400],
            }

        examples = sorted(self.members[i] - {i})[:3]
        return {
            **details(i),
            "id": self.rows[i]["id"],
            "members": [details(k) for k in examples],
        }


def _exact(groups):
    known = {r["id"]: i for i, r in enumerate(groups.rows) if r["published"]}
    for i, row in enumerate(groups.rows):
        if not row["published"] and row["source_uuid"] in known:
            groups.join(i, known[row["source_uuid"]], "exact", 1.0)
    # Process all keys before any weak alias can coalesce two homonyms.
    for field in ("ckey", "normalized"):
        index = defaultdict(set)
        for i, row in enumerate(groups.rows):
            keys = [row[field]] if field == "ckey" else sorted(row[field])
            for key in keys:
                matches = index[(row["family"], row["when"], key)]
                for j in sorted(matches):
                    if groups.join(i, j, "exact", 1.0):
                        break
                matches.add(groups.find(i))


def _blocks(name):
    """Token blocks plus 8 MinHash bands of four values on trigram shingles."""
    for token in name.split():
        if len(token) >= 3:
            yield ("token", token)
    shingles = {name[i : i + 3].encode() for i in range(len(name) - 2)}
    for band in range(8):
        signature = tuple(
            min(crc32(s, seed) for s in shingles)
            for seed in range(4 * band, 4 * band + 4)
        )
        yield ("lsh", band, signature)


def _acronym(name):
    words = name.split()
    if len(words) >= 2:
        return "".join(w[0] for w in words if w not in {"of", "for", "and", "the"})
    return ""


def _unit(row):
    x = np.asarray(row["name_embedding"], dtype=np.float64)
    if not x.size or x.ndim != 1 or not np.isfinite(x).all():
        return None
    length = np.linalg.norm(x)
    return x / length if length else None


def _fuzzy(groups, similarity, decide):
    # Index one profile per exact group. A short name may be an initialism,
    # never a free fuzzy hit (even if its vector happens to be identical).
    index, initials, abbreviations = (
        defaultdict(set),
        defaultdict(set),
        defaultdict(set),
    )
    vectors = {}
    neighbours = defaultdict(set)
    for i, row in enumerate(groups.rows):
        if i != groups.find(i) or row["family"] == "EVENT":
            continue
        names = sorted(
            {n for k in groups.members[i] for n in groups.rows[k]["normalized"]}
        )
        short = {n for n in names if 2 <= len(n) <= 10 and n.isalpha()}
        long = {_acronym(n) for n in names} - {""}
        acronym_hits = {j for n in short for j in initials[n]}
        acronym_hits.update(j for n in long for j in abbreviations[n])
        for a in short:
            abbreviations[a].add(i)
        for a in long:
            initials[a].add(i)
        blocks = {
            block
            for name in names
            if len(name) >= 5 and len(set(name)) >= 4
            for block in _blocks(name)
        }
        # Also retain graph kNN hits with no lexical overlap. The graph
        # adapter records which canonical queries yielded each candidate.
        candidates = {
            j for k in groups.members[i] for j in neighbours[groups.rows[k]["ckey"]]
        }
        vector_hits = candidates.copy()
        for block in blocks:
            if not row["published"]:
                candidates.update(index[block])
            index[block].add(i)
        vec = _unit(row) if blocks else None
        if vec is not None:
            vectors[i] = vec
        if row["published"]:
            for key in row["hit_for"]:
                neighbours[key].add(i)
            continue
        hits = {}
        for j in sorted(candidates | acronym_hits):
            root = groups.find(j)
            if not groups.compatible(i, root):
                continue
            if j in acronym_hits:
                score, method = 0.0, "acronym"
            elif vec is not None and j in vectors and vec.shape == vectors[j].shape:
                score = min(1.0, float(vec @ vectors[j]))
                if score < similarity:
                    continue
                method = (
                    "lsh"
                    if j not in vector_hits
                    and not set(row["name"].casefold().split()).intersection(
                        groups.rows[j]["name"].casefold().split()
                    )
                    else "embedding"
                )
            else:
                continue
            if root not in hits or hits[root][0] < score:
                hits[root] = (score, method)
        if not hits:
            continue
        ranked = sorted(hits, key=lambda k: (-hits[k][0], k))[:5]
        best = ranked[0]
        score, method = hits[best]
        if method != "acronym" and (
            len(ranked) == 1 or score - hits[ranked[1]][0] > 0.02
        ):
            groups.join(i, best, method, score)
            continue
        if not decide:
            continue
        chosen = decide(groups.profile(i), [groups.profile(j) for j in ranked])
        model = None
        if isinstance(chosen, tuple):
            chosen, model = chosen
        selected = next((j for j in ranked if groups.rows[j]["id"] == chosen), None)
        for j in ranked:
            if j != selected:
                groups.reject(i, j)
        if selected is not None:
            groups.join(i, selected, "llm", hits[selected][0], model)
        else:
            groups.evidence[i] = ("llm_reject", score, model)


def _merge(existing, incoming):
    if not incoming or incoming.casefold() in existing.casefold():
        return existing
    if existing.casefold() in incoming.casefold():
        return incoming
    return f"{existing} | {incoming}"


def resolve_mentions(
    mentions,
    *,
    existing=(),
    recent=(),
    decide=None,
    similarity=0.9,
    merge_description=None,
):
    """Return canonical nodes, per-mention UUIDs, and an audit row per mention.

    Existing graph data supersedes cached rows of the same UUID. The optional
    decision callback returns a candidate ID (or None), optionally paired with
    a model label; invalid replies never trigger a merge.
    """
    refs = {str(r["uuid"]): r for r in recent}
    for ref in existing:
        uid = str(ref["uuid"])
        cached = refs.get(uid) or {}
        # A current graph read can miss an embedding while indexes catch up.
        refs[uid] = {
            **ref,
            "name_embedding": ref.get("name_embedding") or cached.get("name_embedding"),
        }
    rows = [_record(r, True) for r in refs.values()]
    rows.extend(_record(m) for m in mentions)
    if len({r["id"] for r in rows if not r["published"]}) != len(rows) - len(refs):
        raise ValueError("Duplicate mention_id in batch")
    rows.sort(
        key=lambda r: (not r["published"], r["ckey"], r["name"], r["type"], r["id"])
    )
    groups = _Components(rows)
    _exact(groups)
    _fuzzy(groups, similarity, decide)
    nodes, by_mention, ledger = {}, {}, []
    occupied = set(refs)
    merge = merge_description or _merge
    for i, row in enumerate(rows):
        if groups.find(i) != i:
            continue
        members = [rows[k] for k in sorted(groups.members[i])]
        incoming = [k for k in sorted(groups.members[i]) if not rows[k]["published"]]
        if not incoming:
            continue
        key = row["ckey"]
        if row["published"]:
            uuid = row["id"]
        else:
            uuid = stable_node_id(row["name"], row["type"], row["happened_at"])
            # Same display name and type, distinct strong IDs (or two events
            # within one day): the old UUID formula cannot distinguish these.
            if uuid in occupied:
                uuid = stable_node_id(
                    row["name"] + "|" + key, row["type"], row["happened_at"]
                )
            if uuid in occupied:
                raise ValueError(
                    "Ambiguous canonical UUID; refusing a destructive merge"
                )
        occupied.add(uuid)
        description = ""
        for member in members:
            description = merge(description, member["description"]) or ""
        aliases = {m["name"] for m in members} | set().union(
            *(m["aliases"] for m in members)
        )
        nodes[uuid] = {
            "uuid": uuid,
            "name": row["name"],
            "type": row["type"],
            "labels": row["labels"],
            "ckey": key,
            "description": description,
            "happened_at": row["happened_at"],
            "strong_ids": sorted(groups.ids[i]),
            "aliases": sorted(aliases - {row["name"]}),
            "aliases_norm": sorted(set().union(*(m["normalized"] for m in members))),
            "name_embedding": next(
                (m["name_embedding"] for m in members if m["name_embedding"]), []
            ),
        }
        for k in incoming:
            m = rows[k]
            by_mention[m["id"]] = uuid
            method, score, model = groups.evidence.get(k, ("new", None, None))
            ledger.append(
                {
                    "mention_id": m["id"],
                    "surface": m["name"][:200],
                    "type": m["type"][:80],
                    "canonical": uuid,
                    "method": method,
                    "score": score,
                    "model": model,
                }
            )
    return {"by_mention": by_mention, "nodes": nodes, "ledger": ledger}
