EMBED_PASSAGE_MAX_CHARS = 6000
EMBED_TOKEN_CAP = 7000

_PREAMBLE_PREFIXES = (
    "session id:",
    "session time:",
    "conversation between",
    "beam dialogue",
    "unit id:",
)


def chunk_text(text: str, max_chars: int = 6000) -> list[str]:
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) <= max_chars:
        return [cleaned] if cleaned else [""]

    # Prefer blank-line paragraphs, then single newlines (dialogue turns),
    # else hard character slices.
    if "\n\n" in cleaned:
        parts = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        joiner = "\n\n"
    elif "\n" in cleaned:
        parts = [p.strip() for p in cleaned.split("\n") if p.strip()]
        joiner = "\n"
    else:
        parts = [cleaned]
        joiner = "\n"

    if not parts:
        parts = [cleaned]

    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{joiner}{part}".strip() if current else part
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if len(part) <= max_chars:
            current = part
            continue
        for i in range(0, len(part), max_chars):
            piece = part[i : i + max_chars].strip()
            if piece:
                chunks.append(piece)
        current = ""
    if current:
        chunks.append(current)
    if not chunks:
        return [cleaned]
    floor = min(400, max(50, max_chars // 4))
    if len(chunks) >= 2 and len(chunks[0]) < floor:
        chunks = [f"{chunks[0]}{joiner}{chunks[1]}"] + chunks[2:]
    return chunks


def session_preamble(text: str) -> str:
    lines: list[str] = []
    for raw in (text or "").splitlines():
        stripped = raw.strip()
        if not stripped:
            if lines:
                break
            continue
        lowered = stripped.lower()
        if any(lowered.startswith(prefix) for prefix in _PREAMBLE_PREFIXES):
            lines.append(stripped)
            continue
        break
    return "\n".join(lines)


def _split_over_token_cap(part: str, max_chars: int, max_tokens: int) -> list[str]:
    from src.core.saving.ingest_cost import count_source_tokens

    pending = [part]
    out: list[str] = []
    while pending:
        current = pending.pop()
        if not current:
            continue
        tokens = count_source_tokens(current)[0]
        if tokens < max_tokens and len(current) <= max_chars:
            out.append(current)
            continue
        if len(current) <= 1:
            out.append(current)
            continue
        mid = max(1, len(current) // 2)
        pending.append(current[mid:].strip())
        pending.append(current[:mid].strip())
    return out


def passage_embed_parts(
    text: str,
    max_chars: int = EMBED_PASSAGE_MAX_CHARS,
    max_tokens: int = EMBED_TOKEN_CAP,
) -> list[str]:
    source = text or ""
    preamble = session_preamble(source)
    body = source
    if preamble:
        body = source[len(preamble) :].lstrip("\n")
    budget = max_chars
    if preamble:
        budget = max(1, max_chars - len(preamble) - 2)
    raw_parts = chunk_text(body, max_chars=budget) if body else [""]
    parts: list[str] = []
    for part in raw_parts:
        if not part:
            continue
        if len(part) <= budget:
            parts.append(part)
            continue
        for i in range(0, len(part), budget):
            piece = part[i : i + budget].strip()
            if piece:
                parts.append(piece)
    if not parts:
        parts = [body] if body else ([source] if source else [])
    prefixed: list[str] = []
    for index, part in enumerate(parts):
        if preamble and (index == 0 or preamble not in part):
            candidate = f"{preamble}\n\n{part}" if part else preamble
        else:
            candidate = part
        prefixed.extend(_split_over_token_cap(candidate, max_chars, max_tokens))
    return [item for item in prefixed if item]


def source_cut(text: str, limit: int) -> int:
    """Choose a contiguous source boundary at or before the character limit."""
    import re

    if len(text) <= limit:
        return len(text)
    prefix = text[:limit]
    floor = limit // 2
    for pattern in (r"\n(?=[ \t]*#{1,6}[ \t])", r"\n[ \t]*\n", r"\n", r"[.!?。！？](?:[ \t]+|$)", r"\s+"):
        boundary = max((match.end() for match in re.finditer(pattern, prefix)), default=0)
        if boundary > floor:
            return boundary
    return limit


def source_context(text: str, start: int, *, include_excerpt: bool = True) -> str:
    """Attach headings and a short preceding excerpt as context only."""
    import re

    if not start:
        return ""
    headings = []
    for match in re.finditer(r"(?m)^\s*(#{1,6})[ \t]+([^\n]+)", text[:start]):
        level = len(match[1])
        headings = [(depth, title) for depth, title in headings if depth < level]
        headings.append((level, match[2][:120]))
    heading_path = " > ".join(title for _, title in headings)
    excerpt = text[max(0, start - 480):start].strip() if include_excerpt else ""
    if not heading_path and not excerpt:
        return ""
    return (
        f"[Prior context for reference only. Extract from the current span.]\n"
        f"{heading_path}\n{excerpt}\n\n[Current span]\n"
    )
