"""What every provider's adapter takes and gives, so the runner and the
record need know nothing of any one provider."""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image


@dataclass
class Request:
    prompt: str
    size: tuple[int, int]
    image: Image.Image | None = None        # the canvas, for the ornament-only route
    editable: np.ndarray | None = None      # where the model may draw on it
    refs: list[tuple[str, Image.Image]] = field(default_factory=list)
    seed: int | None = None                 # for a model that takes one


class NotSent(Exception):
    """The request never reached the provider (an upload failed, or the
    provider could not take it), so it cannot have been done or billed."""


class Lost(Exception):
    """The provider took the request and what became of it is unknown here:
    it may have been done and billed. It has no status, so the runner
    records the outcome as unknown, with the request id to look it up by."""

    def __init__(self, why: str, request_id: str | None = None):
        self.request_id = request_id
        super().__init__(f"{why} (request {request_id})")


@dataclass
class Result:
    png: bytes
    request_id: str | None = None
    seconds: float | None = None
    usage: dict | None = None
    meta: dict = field(default_factory=dict)


_WORD = r"[a-z0-9_.]{1,64}"
_ID = r"[A-Za-z0-9_-]{1,128}"


def error_fields(e: BaseException) -> dict:
    """What of a failure may go into the record: its class, the HTTP status
    of the provider's answer to the request itself (`status`: the runner
    takes it as an answer, and the request as not done), the status of a
    later fetch of a finished request's result (`result_status`, which says
    nothing of whether it was done or billed), the request id, and the
    provider's error type and code when they are plain lowercase words.
    Never the message, which can name an account."""
    import re
    out = {"class": type(e).__name__}
    if isinstance(getattr(e, "status_code", None), int):
        out["status"] = e.status_code
    if isinstance(getattr(e, "result_status", None), int):
        out["result_status"] = e.result_status
    rid = getattr(e, "request_id", None)
    if rid is None and getattr(e, "response", None) is not None:
        rid = e.response.headers.get("x-request-id")
    if isinstance(rid, str) and re.fullmatch(_ID, rid):
        out["request_id"] = rid
    body = getattr(e, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    for k in ("type", "code"):
        v = err.get(k) if isinstance(err, dict) else None
        if isinstance(v, str) and re.fullmatch(_WORD, v):
            out[k] = v
    return out
