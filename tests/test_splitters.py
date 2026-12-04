import numpy as np
import pandas as pd
import pytest

from caketool.core import ConfigError, DataConfig, DataQualityError, load_config
from caketool.data import Split, check_split, make_split


@pytest.fixture
def df():
    rng = np.random.default_rng(3)
    n = 1000
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "x": rng.normal(size=n),
            "y": (rng.random(n) < 0.2).astype(int),
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 100, size=n), unit="D"),
            "g": rng.integers(0, 50, size=n),
        }
    )


def config(**split):
    return load_config(
        {
            "name": "t",
            "task": "binary",
            "data": {"target": "y", "id_columns": ["id"], "time_column": "t", "group_column": "g"},
            "split": split,
        }
    )


def assert_partition(split, n):
    joined = np.concatenate([split.train, split.valid, split.test])
    assert sorted(joined.tolist()) == list(range(n))


class TestRowSplits:
    def test_random_sizes_and_partition(self, df):
        s = make_split(df, config(method="random", test_size=0.2, valid_size=0.1))
        assert s.sizes == {"train": 700, "valid": 100, "test": 200}
        assert_partition(s, len(df))

    def test_reproducible_and_seed_sensitive(self, df):
        a = make_split(df, config(method="random"))
        b = make_split(df, config(method="random"))
        assert a.fingerprint() == b.fingerprint()
        c = make_split(df, load_config(config(method="random"), overrides=["seed=1"]))
        assert a.fingerprint() != c.fingerprint()

    def test_stratified_keeps_proportions(self, df):
        s = make_split(df, config(method="stratified", test_size=0.3, valid_size=0.2))
        rates = [df["y"].iloc[p].mean() for p in (s.train, s.valid, s.test)]
        assert max(rates) - min(rates) < 0.02

    def test_stratified_rejects_nan_target(self, df):
        df.loc[0, "y"] = np.nan
        with pytest.raises(DataQualityError, match="missing"):
            make_split(df, config(method="stratified"))

    def test_stratified_too_few_per_class(self, df):
        small = df.iloc[:10].assign(y=[0] * 9 + [1])
        with pytest.raises(DataQualityError):
            make_split(small, config(method="stratified", test_size=0.2))

    def test_too_few_rows(self, df):
        with pytest.raises(DataQualityError, match="too few"):
            make_split(df.iloc[:2], config(method="random", test_size=0.1))

    def test_empty(self, df):
        with pytest.raises(DataQualityError, match="empty"):
            make_split(df.iloc[:0], config(method="random"))

    def test_no_shuffle_keeps_order(self, df):
        s = make_split(df, config(method="random", shuffle=False))
        assert s.test.min() > s.train.max()

    def test_unknown_method(self, df):
        from caketool.core import PluginError

        with pytest.raises(PluginError):
            make_split(df, config(method="magic"))


class TestTimeSplit:
    def test_no_leakage_and_ties_kept_together(self, df):
        s = make_split(df, config(method="time", test_size=0.2, valid_size=0.1))
        parts = s.apply(df)
        assert parts["train"]["t"].max() < parts["valid"]["t"].min()
        assert parts["valid"]["t"].max() < parts["test"]["t"].min()
        assert_partition(s, len(df))
        time_only = DataConfig(target="y", id_columns=["id"], time_column="t")
        assert not check_split(parts, time_only, time_ordered=True).errors

    def test_cutoff(self, df):
        s = make_split(df, config(method="time", cutoff="2024-03-01"))
        parts = s.apply(df)
        assert (parts["test"]["t"] >= pd.Timestamp("2024-03-01")).all()
        assert (parts["train"]["t"] < pd.Timestamp("2024-03-01")).all()

    def test_string_times_are_parsed(self, df):
        s = make_split(df.assign(t=df["t"].dt.strftime("%Y-%m-%d")), config(method="time"))
        assert len(s.test) > 0

    def test_cutoff_outside_data(self, df):
        with pytest.raises(DataQualityError, match="empty part"):
            make_split(df, config(method="time", cutoff="2030-01-01"))

    def test_missing_time(self, df):
        df.loc[0, "t"] = pd.NaT
        with pytest.raises(DataQualityError, match="missing"):
            make_split(df, config(method="time"))

    def test_needs_time_column(self, df):
        cfg = load_config({"name": "t", "task": "binary", "data": {"target": "y"}, "split": {"method": "time"}})
        with pytest.raises(ConfigError, match="time_column"):
            make_split(df, cfg)

    def test_numeric_time(self, df):
        s = make_split(df.assign(t=np.arange(len(df))), config(method="time", cutoff="900"))
        assert s.sizes["test"] == 100


class TestGroupSplit:
    def test_groups_not_shared(self, df):
        s = make_split(df, config(method="group", test_size=0.2, valid_size=0.2))
        parts = s.apply(df)
        assert not check_split(parts, config().data).errors
        assert parts["test"]["g"].nunique() == 10
        assert_partition(s, len(df))


class TestKFold:
    def test_folds(self, df):
        s = make_split(df, config(method="kfold", n_splits=4, test_size=0.2))
        assert len(s.folds) == 4
        train_set = set(s.train.tolist())
        all_valid = []
        for tr, va in s.folds:
            assert set(tr) | set(va) == train_set
            assert not set(tr) & set(va)
            assert not set(va) & set(s.test.tolist())
            all_valid += va.tolist()
        assert sorted(all_valid) == sorted(train_set)

    def test_rejects_valid_size(self, df):
        with pytest.raises(ConfigError, match="valid_size"):
            make_split(df, config(method="kfold", valid_size=0.1))

    def test_regression(self, df):
        cfg = load_config(
            {"name": "t", "task": "regression", "data": {"target": "x"}, "split": {"method": "kfold", "n_splits": 3}}
        )
        assert len(make_split(df, cfg).folds) == 3


class TestSplitObject:
    def test_overlap_rejected(self):
        with pytest.raises(DataQualityError):
            Split(train=np.array([0, 1]), valid=np.array([], dtype=int), test=np.array([1]), method="x")

    def test_roundtrip(self, df):
        s = make_split(df, config(method="kfold", n_splits=3))
        again = Split.from_dict(s.to_dict())
        assert again.fingerprint() == s.fingerprint()

    def test_apply_omits_empty_valid(self, df):
        s = make_split(df, config(method="random"))
        assert list(s.apply(df)) == ["train", "test"]
