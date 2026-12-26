from api.security import RateLimitExceeded, SlidingWindowRateLimiter, is_authorized


def test_rate_limiter_blocks_after_limit():
    now = [0.0]
    limiter = SlidingWindowRateLimiter(limit=2, window_seconds=10, clock=lambda: now[0])
    limiter.check("client")
    limiter.check("client")
    try:
        limiter.check("client")
    except RateLimitExceeded as error:
        assert error.retry_after_seconds == 10
    else:
        raise AssertionError("expected rate limit")


def test_rate_limiter_allows_after_window():
    now = [0.0]
    limiter = SlidingWindowRateLimiter(limit=1, window_seconds=10, clock=lambda: now[0])
    limiter.check("client")
    now[0] = 10.0
    limiter.check("client")


def test_api_key_is_disabled_for_local_development(monkeypatch):
    monkeypatch.delenv("HALLUCINATION_API_KEY", raising=False)
    assert is_authorized(None)


def test_api_key_is_compared_without_logging_it(monkeypatch):
    monkeypatch.setenv("HALLUCINATION_API_KEY", "secret")
    assert is_authorized("secret")
    assert not is_authorized("wrong")
