"""`qda_quant.hub`: a revision lookup waits out a mirror's quota or a dropped connection (CPU)."""

from __future__ import annotations

import types

import pytest


class Status(Exception):
    """A client error carrying the one thing the retry reads: the HTTP answer."""

    def __init__(self, status: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status}")
        headers = {} if retry_after is None else {"Retry-After": retry_after}
        self.response = types.SimpleNamespace(status_code=status, headers=headers)


def _quiet(monkeypatch) -> list[float]:
    """Record the waits instead of sleeping them."""
    import qda_quant.hub

    slept: list[float] = []
    monkeypatch.setattr(qda_quant.hub, "time", types.SimpleNamespace(sleep=slept.append))
    return slept


def test_a_throttled_lookup_is_retried(monkeypatch):
    import huggingface_hub
    from qda_quant.hub import dataset_sha

    slept = _quiet(monkeypatch)
    calls = []

    class FakeApi:
        def dataset_info(self, repo, revision=None):
            calls.append((repo, revision))
            if len(calls) == 1:
                raise Status(429, retry_after="0")  # the wait the server names, not the doubling backoff
            return types.SimpleNamespace(sha="a" * 40)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    assert dataset_sha("org/chat", "v1.0") == "a" * 40
    assert calls == [("org/chat", "v1.0")] * 2
    assert slept == [0.0]


def test_a_connection_dropped_after_it_was_made_is_retried(monkeypatch):
    import httpx2
    import huggingface_hub
    from qda_quant.hub import dataset_sha

    slept = _quiet(monkeypatch)
    calls = []

    class FakeApi:
        def dataset_info(self, repo, revision=None):
            calls.append(repo)
            if len(calls) == 1:  # the proxy closed a live connection, the case the retry exists for
                raise httpx2.RemoteProtocolError("Server disconnected without sending a response.")
            return types.SimpleNamespace(sha="b" * 40)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    assert dataset_sha("org/chat") == "b" * 40
    assert calls == ["org/chat"] * 2
    assert slept == [2.0]  # the first backoff: the transport named no wait


def test_an_unreachable_endpoint_is_not_retried(monkeypatch):
    import httpx2
    import huggingface_hub
    from qda_quant.hub import model_sha

    slept = _quiet(monkeypatch)
    calls = []

    class FakeApi:
        def model_info(self, repo, revision=None):
            calls.append(repo)
            raise httpx2.ConnectError("Network is unreachable")  # no route or no proxy: the environment

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    with pytest.raises(httpx2.ConnectError):
        model_sha("org/model")
    assert calls == ["org/model"] and slept == []


def test_an_answer_that_cannot_change_is_not_retried(monkeypatch):
    import huggingface_hub
    from qda_quant.hub import model_sha

    slept = _quiet(monkeypatch)
    calls = []

    class FakeApi:
        def model_info(self, repo, revision=None):
            calls.append(repo)
            raise Status(404)  # a missing repository: retrying asks the same question again

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    with pytest.raises(Status):
        model_sha("org/model")
    assert calls == ["org/model"] and slept == []
