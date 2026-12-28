from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable, Mapping

from pydantic import BaseModel, Field

from src.adapters.interfaces.crawler import CrawledArea, CrawledPage
from src.core.saving.help_center_crawl import normalize_source_key, page_source_key

MAX_UNIT_CHARS = 4000
WHOLE_PAGE = "page"
_ROTATING_TOKENS = re.compile(r"(/cdn-cgi/l/email-protection)#[0-9a-fA-F]+")
_SLUG = re.compile(r"[^a-z0-9]+")


class LedgerSection(BaseModel):
    key: str
    area_id: str
    hash: str
    title: str = ""
    chars: int = 0


class UndoneUpdate(BaseModel):
    imports: list[str] = Field(default_factory=list)
    page_hash: str | None = None
    text_hash: str | None = None
    missing: bool = False


class LedgerPage(BaseModel):
    source_id: str
    page_key: str
    url: str
    requested_url: str = ""
    title: str = ""
    page_hash: str | None = None
    live: bool = True
    version: int = 0
    import_id: str = ""
    areas: dict[str, tuple[str, bool]] = Field(default_factory=dict)
    sections: list[LedgerSection] = Field(default_factory=list)
    undone: UndoneUpdate | None = None

    @property
    def document_id(self) -> str:
        return ledger_id(self.source_id, self.page_key)

    @property
    def chars(self) -> int:
        return sum(section.chars for section in self.sections)


class PendingSection(LedgerSection):
    text: str
    heading_path: list[str] = Field(default_factory=list)


class PageChange(BaseModel):
    page_key: str
    base_version: int = 0
    is_new: bool = False
    next_page: LedgerPage
    pending: list[PendingSection] = Field(default_factory=list)
    shared: list[LedgerSection] = Field(default_factory=list)
    removed: list[LedgerSection] = Field(default_factory=list)

    @property
    def is_change(self) -> bool:
        return bool(self.pending or self.shared or self.removed)


class SectionHolders:
    def __init__(self, pages: Iterable[LedgerPage]):
        self._pages: dict[str, set[tuple[str, str]]] = {}
        self._holders: dict[str, set[tuple[str, str]]] = {}
        for page in pages:
            self.add(page)

    def add(self, page: LedgerPage) -> None:
        for section in page.sections if page.live else []:
            self._holders.setdefault(section.key, set()).add((page.page_key, section.hash))
            self._pages.setdefault(page.page_key, set()).add((section.key, section.hash))

    def replace(self, page: LedgerPage) -> None:
        for key, digest in self._pages.pop(page.page_key, set()):
            self._holders[key].discard((page.page_key, digest))
        self.add(page)

    def held(self, key: str, *, besides: str = "", digest: str | None = None) -> bool:
        return any(
            holder != besides and digest in {None, found}
            for holder, found in self._holders.get(key, ())
        )


def ledger_id(source_id: str, page_key: str) -> str:
    return hashlib.sha256(f"{source_id}\0{page_key}".encode()).hexdigest()[:40]


def page_key_for(page: CrawledPage) -> str:
    return page_source_key(page) or page.canonical_url or page.url


def stable_text(text: str) -> str:
    lines = [line.rstrip() for line in _ROTATING_TOKENS.sub(r"\1", text or "").splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def stable_hash(text: str) -> str:
    return hashlib.sha256(stable_text(text).encode()).hexdigest()


def slug(text: str) -> str:
    return _SLUG.sub("-", (text or "").lower()).strip("-")[:80] or "section"


def _area_text(area: CrawledArea) -> str:
    return f"## {area.heading}\n\n{area.text}".strip() if area.heading else area.text.strip()


def _page_areas(page: CrawledPage) -> list[CrawledArea]:
    if page.areas:
        return page.areas
    used: set[str] = set()
    areas = []
    for section in page.sections:
        area_id = _unused(slug(section.title), used)
        used.add(area_id)
        areas.append(CrawledArea(id=area_id, heading=section.title, text=section.text))
    if not areas and page.text.strip():
        areas.append(CrawledArea(id=WHOLE_PAGE, text=page.text))
    return areas


def _kept_areas(page: CrawledPage, previous: LedgerPage | None):
    decisions: dict[str, tuple[str, bool]] = {}
    by_hash: dict[str, bool] = {}
    if previous:
        by_hash = {digest: keep for digest, keep in previous.areas.values()}
    kept = []
    for area in _page_areas(page):
        digest = stable_hash(_area_text(area))
        keep = by_hash.get(digest, not area.chrome)
        decisions[area.id] = (digest, keep)
        if keep and area.text.strip():
            kept.append(area)
    return kept, decisions


def _units_below(areas: list[CrawledArea], depth: int):
    groups: dict[str, list[CrawledArea]] = {}
    for area in areas:
        groups.setdefault("/".join(area.id.split("/")[: depth + 1]), []).append(area)
    for key, group in groups.items():
        yield from _split_group(key, group, depth)


def _split_group(key: str, group: list[CrawledArea], depth: int):
    text = "\n\n".join(_area_text(area) for area in group)
    nested = [area for area in group if area.id != key]
    if len(text) <= MAX_UNIT_CHARS or not nested:
        yield key, group, text
        return
    own = [area for area in group if area.id == key]
    if own:
        yield key, own, "\n\n".join(_area_text(area) for area in own)
    yield from _units_below(nested, depth + 1)


def _unused(base: str, used: Iterable[str]) -> str:
    taken = set(used)
    if base not in taken:
        return base
    index = 2
    while f"{base}~{index}" in taken:
        index += 1
    return f"{base}~{index}"


def page_units(areas: list[CrawledArea]) -> list[tuple[str, list[CrawledArea], str]]:
    if not areas:
        return []
    text = "\n\n".join(_area_text(area) for area in areas)
    if len(text) <= MAX_UNIT_CHARS:
        return [(WHOLE_PAGE, areas, text)]
    return list(_units_below(areas, 0))


def same_page(page: CrawledPage, previous: LedgerPage | None) -> bool:
    return bool(previous and previous.live and previous.page_hash and (
        page.unchanged or page.content_hash == previous.page_hash
    ))


def text_hash(page: LedgerPage) -> str:
    return hashlib.sha256("\0".join(sorted(section.hash for section in page.sections)).encode()).hexdigest()


def was_undone(page: CrawledPage, change: PageChange | None, previous: LedgerPage | None) -> bool:
    undone = previous.undone if previous else None
    if undone is None or not undone.text_hash:
        return False
    if undone.page_hash and (page.unchanged or page.content_hash == undone.page_hash):
        return True
    return bool(change and text_hash(change.next_page) == undone.text_hash)


def diff_page(source_id: str, page: CrawledPage, previous: LedgerPage | None) -> PageChange | None:
    page_key = page_key_for(page)
    if same_page(page, previous):
        return None
    areas, decisions = _kept_areas(page, previous)
    units = page_units(areas)
    if not units:
        return None
    headings = {area.id: area.heading for area in page.areas}
    known = list(previous.sections) if previous else []
    matched: dict[int, LedgerSection] = {}
    for index, (_, _, text) in enumerate(units):
        digest = stable_hash(text)
        hit = next((item for item in known if item.hash == digest), None)
        if hit:
            matched[index] = hit
            known.remove(hit)
    used = {section.key for section in matched.values()}
    sections: list[LedgerSection] = []
    pending: list[PendingSection] = []
    for index, (area_id, members, text) in enumerate(units):
        title = members[0].heading or page.title or "Main content"
        kept = matched.get(index)
        if kept:
            sections.append(kept.model_copy(update={"area_id": area_id, "title": title}))
            continue
        replaced = next((item for item in known if item.area_id == area_id), None)
        if replaced:
            known.remove(replaced)
            key = replaced.key
        else:
            reserved = used | {item.key for item in known}
            key = _unused(f"{page_key}#{area_id}", reserved)
        used.add(key)
        parts = area_id.split("/")
        path = [headings.get("/".join(parts[: size + 1])) for size in range(len(parts))]
        section = PendingSection(
            key=key, area_id=area_id, hash=stable_hash(text), title=title,
            chars=len(text), text=text, heading_path=[item for item in path if item] or [title],
        )
        pending.append(section)
        sections.append(LedgerSection(**section.model_dump(exclude={"text", "heading_path"})))
    next_page = LedgerPage(
        source_id=source_id, page_key=page_key, url=page.url,
        requested_url=page.requested_url or page.url, title=page.title or "",
        page_hash=page.content_hash, version=(previous.version if previous else 0) + 1,
        areas=decisions, sections=sections,
    )
    return PageChange(
        page_key=page_key, base_version=previous.version if previous else 0,
        is_new=previous is None or not previous.live, next_page=next_page,
        pending=pending, removed=known,
    )


def share_sections(
    changes: Mapping[str, PageChange], ledger: Mapping[str, LedgerPage], removed: Iterable[str],
) -> None:
    gone = set(removed)
    stored: dict[str, str] = {}
    taken: set[str] = set()
    for page_key, page in ledger.items():
        if page.live and page_key not in gone and page_key not in changes:
            for section in page.sections:
                stored.setdefault(section.hash, section.key)
                taken.add(section.key)
    for change in changes.values():
        waiting = {(section.key, section.hash) for section in change.pending}
        for section in change.next_page.sections:
            if (section.key, section.hash) not in waiting:
                stored.setdefault(section.hash, section.key)
                taken.add(section.key)
    for page_key, change in changes.items():
        _share_page(change, ledger.get(page_key), stored, taken)


def _share_page(
    change: PageChange, previous: LedgerPage | None, stored: dict[str, str], taken: set[str],
) -> None:
    before = previous.sections if previous and previous.live else []
    reserved = {section.key for section in [*change.pending, *before]}
    pending: list[PendingSection] = []
    shared: list[LedgerSection] = []
    keys: dict[tuple[str, str], str] = {}
    for section in change.pending:
        key = stored.get(section.hash)
        repeated = key is not None
        if key is None:
            key = section.key
            if key in taken:
                key = _unused(f"{change.page_key}#{section.area_id}", taken | reserved)
            stored[section.hash] = key
            taken.add(key)
        keys.setdefault((section.key, section.hash), key)
        if repeated:
            shared.append(LedgerSection(
                key=key, area_id=section.area_id, hash=section.hash, title=section.title, chars=section.chars,
            ))
        else:
            pending.append(section.model_copy(update={"key": key}))
    sections = [
        section.model_copy(update={"key": keys.get((section.key, section.hash), section.key)})
        for section in change.next_page.sections
    ]
    used = {section.key for section in sections}
    change.pending, change.shared = pending, shared
    change.removed = [section for section in before if section.key not in used]
    change.next_page = change.next_page.model_copy(update={"sections": sections})


def settle_page(change: PageChange, previous: LedgerPage | None, landed: set[str]) -> LedgerPage:
    pending = {section.key for section in [*change.pending, *change.shared]}
    if pending <= landed:
        return change.next_page
    before = {section.key: section for section in (previous.sections if previous else [])}
    sections = []
    for section in change.next_page.sections:
        if section.key not in pending or section.key in landed:
            sections.append(section)
        elif section.key in before:
            sections.append(before[section.key])
    sections.extend(change.removed)
    return change.next_page.model_copy(update={"page_hash": None, "sections": sections})


def moved_pages(pages: Iterable[CrawledPage], ledger: Mapping[str, LedgerPage]) -> set[str]:
    targets: dict[str, str] = {}
    live: set[str] = set()
    for page in pages:
        if page.skip_reason:
            continue
        key = page_key_for(page)
        live.add(key)
        requested = normalize_source_key(page.requested_url)
        if requested and requested != key:
            targets[requested] = key
    return {
        origin for origin, target in targets.items()
        if origin not in live and target in live and origin in ledger and ledger[origin].live
    }


def prefer_canonical(pages: Iterable[CrawledPage]) -> list[CrawledPage]:
    chosen: dict[str, CrawledPage] = {}
    for page in pages:
        key = page_key_for(page)
        current = chosen.get(key)
        exact = normalize_source_key(page.requested_url or page.url) == key
        if current is None or (current.skip_reason and not page.skip_reason):
            chosen[key] = page
        elif exact and not page.skip_reason and (
            normalize_source_key(current.requested_url or current.url) != key
        ):
            chosen[key] = page
    return list(chosen.values())


def source_pages(brain_id: str) -> Any:
    from src.core.saving.pipeline_store import collection

    pages = collection(brain_id, "source_pages")
    pages.create_index("source_id")
    return pages


def source_changes(brain_id: str) -> Any:
    from src.core.saving.pipeline_store import collection

    changes = collection(brain_id, "source_changes")
    changes.create_index("import_id")
    return changes


def load_ledger(brain_id: str, source_id: str) -> dict[str, LedgerPage]:
    pages = (LedgerPage.model_validate(row) for row in source_pages(brain_id).find({"source_id": source_id}))
    return {page.page_key: page for page in pages}


def load_page(brain_id: str, source_id: str, page_key: str) -> LedgerPage | None:
    row = source_pages(brain_id).find_one({"_id": ledger_id(source_id, page_key)})
    return LedgerPage.model_validate(row) if row else None


def save_page(brain_id: str, page: LedgerPage, current: LedgerPage | None) -> bool:
    document = page.model_dump(mode="json")
    pages = source_pages(brain_id)
    if current is None:
        pages.update_one({"_id": page.document_id}, {"$setOnInsert": document}, upsert=True)
        stored = pages.find_one({"_id": page.document_id})
        return bool(stored and stored.get("import_id") == page.import_id)
    result = pages.update_one(
        {"_id": page.document_id, "version": current.version}, {"$set": document},
    )
    return result.matched_count == 1


def forget_import(brain_id: str, import_id: str) -> None:
    if not import_id:
        return
    pages, changes = source_pages(brain_id), source_changes(brain_id)
    documents = [row["change"] for row in changes.find({"import_id": import_id}) if row.get("change")]
    written = {(section["key"], section["hash"]) for change in documents for section in change["pending"]}
    pages.delete_many({"import_id": import_id})
    for source_id in {change["next_page"]["source_id"] for change in documents}:
        for page in load_ledger(brain_id, source_id).values():
            kept = [section for section in page.sections if (section.key, section.hash) not in written]
            if len(kept) < len(page.sections):
                save_page(brain_id, page.model_copy(update={
                    "sections": kept, "page_hash": None, "version": page.version + 1,
                }), page)
    changes.delete_many({"import_id": import_id})


def forget_source(brain_id: str, source_id: str) -> None:
    if not source_id:
        return
    source_pages(brain_id).delete_many({"source_id": source_id})
