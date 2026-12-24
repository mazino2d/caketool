"""Downloading BigQuery results when the Storage Read API is not allowed."""

import pandas as pd
import pytest

from caketool.data.bigquery import to_frame


class _Result:
    def __init__(self, error=None):
        self.error, self.calls = error, []

    def to_dataframe(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None and kwargs.get("create_bqstorage_client", True):
            raise self.error
        return pd.DataFrame({"x": [1]})


def test_falls_back_to_rest_when_read_sessions_are_denied():
    denied = PermissionError(
        "403 request failed: the user does not have 'bigquery.readsessions.create' permission for 'projects/p'"
    )
    result = _Result(denied)
    assert to_frame(result)["x"].tolist() == [1]
    assert result.calls == [{}, {"create_bqstorage_client": False}]


def test_uses_the_default_download_when_allowed():
    result = _Result()
    to_frame(result)
    assert result.calls == [{}]


def test_other_errors_are_raised():
    result = _Result(RuntimeError("400 Syntax error"))
    with pytest.raises(RuntimeError, match="Syntax error"):
        to_frame(result)
    assert result.calls == [{}]
