from __future__ import annotations

HYBRID_METADATA = "hybrid+metadata"
HYBRID_UNDATED = "hybrid_undated"
BRAINAPI = "brainapi"
BRAINAPI_UNDATED = "brainapi_undated"
RAWLOG = "rawlog"

HYBRID_ARMS = (HYBRID_METADATA, HYBRID_UNDATED)
BRAINAPI_ARMS = (BRAINAPI, BRAINAPI_UNDATED)
ALL_ARMS = (
    HYBRID_METADATA,
    HYBRID_UNDATED,
    RAWLOG,
    BRAINAPI,
    BRAINAPI_UNDATED,
)
SMOKE_ARMS = ALL_ARMS

_ALIASES = {
    "hybrid": HYBRID_METADATA,
    "hybrid_baseline": HYBRID_METADATA,
    "hybrid_metadata": HYBRID_METADATA,
    "hybrid+metadata": HYBRID_METADATA,
    "hybrid_undated": HYBRID_UNDATED,
    "hybrid-undated": HYBRID_UNDATED,
    "brainapi": BRAINAPI,
    "brainapi_undated": BRAINAPI_UNDATED,
    "brainapi-undated": BRAINAPI_UNDATED,
    "rawlog": RAWLOG,
    "raw_log": RAWLOG,
    "agentic_log": RAWLOG,
    "agentic-search": RAWLOG,
}


def canonical_arm(name: str) -> str:
    key = (name or "").strip().lower().replace(" ", "")
    if key not in _ALIASES:
        raise SystemExit(
            f"Unknown system {name!r}. Choose from: "
            + ", ".join(ALL_ARMS)
            + " (aliases: hybrid, hybrid_baseline, hybrid_undated, "
            "brainapi, brainapi_undated, rawlog)."
        )
    return _ALIASES[key]


def expand_systems(names: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for name in names:
        arm = canonical_arm(name)
        if arm not in seen:
            seen.add(arm)
            out.append(arm)
    return out


def is_hybrid(arm: str) -> bool:
    return arm in HYBRID_ARMS


def is_brainapi(arm: str) -> bool:
    return arm in BRAINAPI_ARMS


def is_undated(arm: str) -> bool:
    return arm in {HYBRID_UNDATED, BRAINAPI_UNDATED}


def brain_suffix(arm: str) -> str:
    if arm == BRAINAPI_UNDATED:
        return "undated"
    return ""
