def collect_pages(fetch, page_size: int) -> list:
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    offset = 0
    items: list = []
    while True:
        page = list(fetch(limit=page_size, offset=offset) or [])
        if not page:
            break
        items.extend(page)
        if len(page) < page_size:
            break
        offset += len(page)
    return items
