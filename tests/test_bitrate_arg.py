import pytest

from kukkiri import cli


def test_positive():
    assert cli._positive("12") == 12.0 and cli._positive("2.5") == 2.5
    for bad in ("0", "-3", "abc", "nan", "inf", "1e309", "20000"):
        with pytest.raises(Exception):
            cli._positive(bad)
