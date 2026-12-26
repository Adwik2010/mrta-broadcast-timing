from demo import compare
import pytest


def test_shared_opening():
    results = compare(5_206_852)
    assert results[3] == (78, 83)
    assert results.count((78, 78)) == 5


def test_overlapping_claims_fail_screen():
    with pytest.raises(ValueError):
        compare(5_200_000)
