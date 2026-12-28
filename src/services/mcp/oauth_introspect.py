import hmac
import os

from starlette.responses import JSONResponse

INTROSPECT_SECRET_HEADER = "X-Internal-Introspect-Secret"
_NO_STORE = {"Cache-Control": "no-store"}


def internal_introspect_secret() -> str:
    return (
        os.getenv("INTERNAL_INTROSPECT_SECRET", "").strip()
        or os.getenv("BRAINAPI_KEY_AUTH_SECRET")
        or os.getenv("USAGE_CONTEXT_SECRET", "").strip()
    )


def bearer_from_request(request) -> str:
    raw = request.headers.get("authorization") or ""
    if raw.startswith("Bearer: "):
        return raw[8:].strip()
    if raw.lower().startswith("bearer "):
        return raw[7:].strip()
    return ""


def _unauthorized():
    return JSONResponse({"error": "unauthorized"}, status_code=401, headers=dict(_NO_STORE))


def _secrets_match(provided: str, expected: str) -> bool:
    if not expected:
        return False
    try:
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
    except (TypeError, ValueError):
        return False


def make_introspect_handler(get_provider):
    async def oauth_introspect(request):
        expected = internal_introspect_secret()
        provided = request.headers.getlist(INTROSPECT_SECRET_HEADER)
        if (
            len(expected) < 32
            or len(provided) != 1
            or not _secrets_match(provided[0], expected)
        ):
            return _unauthorized()
        provider = get_provider()
        if provider is None:
            return JSONResponse({"active": False}, headers=dict(_NO_STORE))
        token = bearer_from_request(request)
        return JSONResponse(provider.introspect_bearer(token), headers=dict(_NO_STORE))

    return oauth_introspect
