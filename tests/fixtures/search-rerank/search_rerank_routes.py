from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
def health():
    return {"plugin": "search-rerank", "ok": True}
