from abc import ABC, abstractmethod
from typing import Optional, Callable

from pydantic import BaseModel, Field


class CrawledSection(BaseModel):
    title: str
    text: str
    heading_path: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


class CrawledArea(BaseModel):
    id: str
    heading: str = ""
    text: str = ""
    chrome: bool = False


class KnownPage(BaseModel):
    url: str
    content_hash: str


class CrawledPage(BaseModel):
    url: str
    canonical_url: Optional[str] = None
    title: Optional[str] = None
    page_type: Optional[str] = None
    text: str
    content_hash: Optional[str] = None
    status_code: Optional[int] = None
    sections: list[CrawledSection] = Field(default_factory=list)
    skip_reason: Optional[str] = None
    requested_url: Optional[str] = None
    areas: list[CrawledArea] = Field(default_factory=list)
    unchanged: bool = False


class CrawlRequest(BaseModel):
    url: str
    max_pages: int = 10
    allowed_domains: list[str] = Field(default_factory=list)
    allowed_path_prefixes: list[str] = Field(default_factory=list)
    idempotency_key: str
    known_pages: list[KnownPage] = Field(default_factory=list)
    on_progress: Optional[Callable[[dict], None]] = Field(default=None, exclude=True)


class CrawlerClient(ABC):
    @abstractmethod
    def crawl_pages(self, request: CrawlRequest) -> list[CrawledPage]:
        raise NotImplementedError("crawl_pages method not implemented")
