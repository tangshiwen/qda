"""Hub lookups that outlast a mirror's rate limit or a proxy that drops a request.

`HfApi.dataset_info` and `HfApi.model_info` go through the client's plain request path: the first 429
raises, and so does a proxy that closes a live connection (`RemoteProtocolError: Server disconnected
without sending a response`). The file paths do not (`hf_hub_download`, `snapshot_download` back off and
honour `Retry-After`), so a step whose download would have waited died on the lookup that came before it.
A mirror named by `HF_ENDPOINT` (hf-mirror) serves one quota for everything behind it, so its 429 names a
reset a minute or two away: a lookup that waits is the same lookup that succeeds.

Retried: HTTP statuses that may arrive later, and transport failures after a connection was established
(the peer dropped or stalled the request). A connection that cannot be established at all (`ConnectError`:
no proxy at that address, no route) is not retried — that is the environment, and waiting minutes on it
would hide a configuration problem behind an eventual traceback.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

#: Answers that may arrive later: a quota (429), a proxy's own timeout (408), an endpoint restarting (5xx).
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
#: Waits double from `BASE_WAIT` to `MAX_WAIT`; nine attempts cover a five-minute window (~366 s of waiting).
ATTEMPTS = 9
BASE_WAIT, MAX_WAIT = 2.0, 120.0


def dataset_sha(repo: str, revision: str | None = None) -> str | None:
    """The dataset's commit hash at `revision` (None: the default branch), retried while the Hub throttles."""
    from huggingface_hub import HfApi

    api = HfApi()
    return _retried(lambda: _asked(api.dataset_info, repo, revision).sha, f"dataset {repo}")


def model_sha(repo: str, revision: str | None = None) -> str | None:
    """The model's commit hash at `revision` (None: the default branch), retried while the Hub throttles."""
    from huggingface_hub import HfApi

    api = HfApi()
    return _retried(lambda: _asked(api.model_info, repo, revision).sha, f"model {repo}")


def _asked(info: Callable[..., Any], repo: str, revision: str | None) -> Any:
    """``info(repo)`` when no revision is named: both lookups read the main branch by default."""
    return info(repo) if revision is None else info(repo, revision=revision)


def _retried(lookup: Callable[[], T], what: str) -> T:
    wait = BASE_WAIT
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return lookup()
        except Exception as e:  # noqa: BLE001  (the client's transport errors share no common base)
            response = getattr(e, "response", None)
            status = getattr(response, "status_code", None)
            transient = status in RETRY_STATUS or (status is None and _dropped(e))
            if not transient or attempt == ATTEMPTS:
                raise
            named = _retry_after(response)
            delay = wait if named is None else named
            why = f"HTTP {status}" if status is not None else type(e).__name__
            print(
                f"hub: {what}: {why}, retrying in {delay:.0f} s (attempt {attempt}/{ATTEMPTS})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            wait = min(wait * 2, MAX_WAIT)
    raise AssertionError("unreachable: the last attempt returns or raises")  # for the type checker


def _dropped(error: Exception) -> bool:
    """A transport failure after the connection was established: the peer closed or stalled the request.

    `ConnectError` is left out on purpose: nothing was reached at all (no proxy at the address, no route), and
    that is the environment's answer, not a request to repeat.
    """
    try:
        import httpx2 as _http  # the hub client's transport
    except ImportError:  # pragma: no cover - an older hub build
        import httpx as _http
    return isinstance(
        error,
        (_http.RemoteProtocolError, _http.TimeoutException, _http.ReadError, _http.WriteError, _http.CloseError),
    )


def _retry_after(response: Any) -> float | None:
    """The wait the server named, in seconds (`Retry-After` may also be an HTTP date: then the backoff)."""
    try:
        return min(max(float(response.headers.get("Retry-After", "")), 0.0), MAX_WAIT)
    except (AttributeError, TypeError, ValueError):
        return None
