import pytest

from caketool.core import ConfigError, ExperimentConfig, apply_overrides, load_config, save_config


class TestLoadConfig:
    def test_defaults(self, minimal_config_dict):
        cfg = load_config(minimal_config_dict)
        assert cfg.seed == 42
        assert cfg.split.method == "stratified"
        assert cfg.tracking.backend == "local"
        assert cfg.model.params == {}

    def test_regression_defaults_to_random_split(self, minimal_config_dict):
        cfg = load_config({**minimal_config_dict, "task": "regression"})
        assert cfg.split.method == "random"

    def test_regression_rejects_stratified(self, minimal_config_dict):
        with pytest.raises(ConfigError, match="stratified"):
            load_config({**minimal_config_dict, "task": "regression", "split": {"method": "stratified"}})

    def test_from_yaml_with_overrides(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text("name: demo\ntask: binary\ndata:\n  target: y\nmodel:\n  params:\n    max_depth: 3\n")
        cfg = load_config(path, overrides=["model.params.max_depth=6", "seed=7", "data.id_columns=[id]"])
        assert cfg.model.params["max_depth"] == 6
        assert cfg.seed == 7
        assert cfg.data.id_columns == ["id"]

    def test_missing_file(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            load_config(tmp_path / "nope.yaml")

    def test_non_mapping_yaml(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text("- a\n- b\n")
        with pytest.raises(ConfigError, match="mapping"):
            load_config(path)

    def test_invalid_yaml(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text("name: [unclosed\n")
        with pytest.raises(ConfigError, match="not valid YAML"):
            load_config(path)

    def test_unknown_key_is_rejected(self, minimal_config_dict):
        with pytest.raises(ConfigError, match="modle"):
            load_config({**minimal_config_dict, "modle": {}})

    def test_error_lists_every_field(self):
        with pytest.raises(ConfigError) as exc:
            load_config({"task": "ranking"})
        msg = str(exc.value)
        assert "name" in msg and "task" in msg and "data" in msg

    @pytest.mark.parametrize(
        "split",
        [{"test_size": 0}, {"test_size": 1.0}, {"test_size": 0.6, "valid_size": 0.4}, {"n_splits": 1}],
    )
    def test_invalid_split(self, minimal_config_dict, split):
        with pytest.raises(ConfigError):
            load_config({**minimal_config_dict, "split": split})

    def test_features_overlapping_target(self, minimal_config_dict):
        data = {"target": "y", "features": ["a", "y"]}
        with pytest.raises(ConfigError, match="overlap"):
            load_config({**minimal_config_dict, "data": data})

    def test_seed_range(self, minimal_config_dict):
        with pytest.raises(ConfigError):
            load_config({**minimal_config_dict, "seed": -1})

    def test_copy_from_config(self, minimal_config_dict):
        base = load_config(minimal_config_dict)
        other = load_config(base, overrides=["seed=1"])
        assert base.seed == 42 and other.seed == 1


class TestOverrides:
    def test_types(self):
        out = apply_overrides({}, ["a.b=3", "a.c=0.5", "d=true", "e=null", "f=hello", "g=[1, 2]"])
        assert out == {"a": {"b": 3, "c": 0.5}, "d": True, "e": None, "f": "hello", "g": [1, 2]}

    def test_does_not_mutate_input(self):
        data = {"a": {"b": 1}}
        apply_overrides(data, ["a.b=2"])
        assert data == {"a": {"b": 1}}

    def test_value_with_equals_sign(self):
        assert apply_overrides({}, ["q=x=1"]) == {"q": "x=1"}

    @pytest.mark.parametrize("item", ["novalue", "=3", "a..b=1"])
    def test_malformed(self, item):
        with pytest.raises(ConfigError):
            apply_overrides({}, [item])

    def test_descend_into_scalar(self):
        with pytest.raises(ConfigError, match="not a mapping"):
            apply_overrides({"a": 1}, ["a.b=2"])


class TestHashAndSave:
    def test_hash_is_stable_and_sensitive(self, minimal_config_dict):
        a = load_config(minimal_config_dict)
        b = load_config(dict(minimal_config_dict))
        c = load_config(minimal_config_dict, overrides=["seed=1"])
        assert a.config_hash() == b.config_hash()
        assert a.config_hash() != c.config_hash()
        assert len(a.config_hash()) == 64

    def test_explicit_default_hashes_like_implicit(self, minimal_config_dict):
        explicit = load_config({**minimal_config_dict, "seed": 42, "split": {"method": "stratified"}})
        assert explicit.config_hash() == load_config(minimal_config_dict).config_hash()

    def test_save_roundtrip(self, minimal_config_dict, tmp_path):
        cfg = load_config(minimal_config_dict, overrides=["model.params.lr=0.1"])
        path = save_config(cfg, tmp_path / "out" / "cfg.yaml")
        again = load_config(path)
        assert again == cfg
        assert again.config_hash() == cfg.config_hash()

    def test_direct_construction(self):
        cfg = ExperimentConfig(name="x", task="multiclass", data={"target": "label"})
        assert cfg.split.method == "stratified"
