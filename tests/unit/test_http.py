import pytest
import requests

from kripto_lab.data import http


class _R:
    def __init__(self, status, headers=None):
        self.status_code = status
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class _S:
    def __init__(self, seq):
        self.seq = list(seq)

    def get(self, url, params=None, timeout=None):
        item = self.seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_retries_connection_error_then_succeeds():
    waits = []
    s = _S([requests.ConnectionError("x"), _R(503), _R(200)])
    assert http.get_with_retry(s, "u", sleep=waits.append).status_code == 200
    assert waits == [1.0, 2.0]


def test_gives_up_after_max_retries():
    s = _S([_R(429)] * 3)
    with pytest.raises(RuntimeError):
        http.get_with_retry(s, "u", max_retries=2, sleep=lambda _: None)


def test_non_retryable_error_raises_immediately():
    s = _S([_R(404)])
    with pytest.raises(requests.HTTPError):
        http.get_with_retry(s, "u", sleep=lambda _: None)


def test_session_has_generic_user_agent():
    assert http.make_session().headers["User-Agent"] == http.USER_AGENT


def test_bad_retry_after_header_falls_back_and_is_capped():
    waits = []
    s = _S(
        [
            _R(429, {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
            _R(429, {"Retry-After": "99999"}),
            _R(200),
        ]
    )
    http.get_with_retry(s, "u", sleep=waits.append)
    assert waits == [1.0, http.MAX_WAIT_S]
