from hallucination_detector.cache import VerificationCache
from hallucination_detector.schemas import Claim, ClaimVerdict, VerdictLabel


def _verdict():
    return ClaimVerdict(
        claim=Claim(id="claim-1", text="A fact", index=0),
        label=VerdictLabel.SUPPORTED,
        confidence=0.9,
        reason="cached",
    )


def test_cache_put_get_and_stats(tmp_path):
    cache = VerificationCache(tmp_path / "cache.sqlite3")
    assert cache.get("s", "a", "c", "mock", "model", "v1") is None
    cache.put("s", "a", "c", "mock", "model", "v1", _verdict())
    loaded = cache.get("s", "a", "c", "mock", "model", "v1")
    assert loaded is not None
    assert loaded.claim.id == "claim-1"
    assert cache.stats()["hits"] == 1
    assert cache.stats()["misses"] == 1
    assert cache.stats()["entries"] == 1
