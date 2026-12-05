import sys
import types

import pytest

from caketool.core import PluginError, PluginRegistry


@pytest.fixture
def registry():
    return PluginRegistry(entry_point_group=None)


class TestPluginRegistry:
    def test_register_and_get(self, registry):
        @registry.register("tracker", "noop")
        class Noop:
            pass

        assert registry.get("tracker", "noop") is Noop
        assert registry.names("tracker") == ["noop"]
        assert registry.kinds() == ["tracker"]

    def test_register_object_directly(self, registry):
        registry.register("metric", "one", lambda: 1)
        assert registry.get("metric", "one")() == 1

    def test_duplicate_raises(self, registry):
        registry.register("model", "a", object())
        with pytest.raises(PluginError, match="already registered"):
            registry.register("model", "a", object())

    def test_override(self, registry):
        registry.register("model", "a", 1)
        registry.register("model", "a", 2, override=True)
        assert registry.get("model", "a") == 2

    def test_unknown_lists_known(self, registry):
        registry.register("model", "a", 1)
        with pytest.raises(PluginError, match="Registered: a"):
            registry.get("model", "b")

    def test_lazy_resolves_once(self, registry, monkeypatch):
        mod = types.ModuleType("fake_plugin_mod")
        mod.Thing = object()
        monkeypatch.setitem(sys.modules, "fake_plugin_mod", mod)
        registry.register_lazy("model", "thing", "fake_plugin_mod:Thing")
        assert registry.get("model", "thing") is mod.Thing
        monkeypatch.delitem(sys.modules, "fake_plugin_mod")
        assert registry.get("model", "thing") is mod.Thing  # cached

    def test_lazy_bad_attribute(self, registry):
        registry.register_lazy("model", "bad", "json:NoSuchThing")
        with pytest.raises(PluginError, match="Cannot load"):
            registry.get("model", "bad")

    def test_lazy_missing_extra_gives_install_hint(self, registry, monkeypatch):
        monkeypatch.setitem(sys.modules, "lightgbm", None)  # makes `import lightgbm` fail
        registry.register_lazy("model", "lgbm", "lightgbm:LGBMClassifier")
        with pytest.raises(ImportError, match=r"caketool\[lightgbm\]"):
            registry.get("model", "lgbm")

    def test_lazy_missing_unknown_module(self, registry):
        registry.register_lazy("model", "ghost", "no_such_module_xyz:Thing")
        with pytest.raises(PluginError, match="Cannot load"):
            registry.get("model", "ghost")

    def test_entry_points(self, monkeypatch):
        mod = types.ModuleType("ep_mod")
        mod.Adapter = object()
        monkeypatch.setitem(sys.modules, "ep_mod", mod)

        class FakeEP:
            name = "model.ext"
            value = "ep_mod:Adapter"

        monkeypatch.setattr("caketool.core.registry.entry_points", lambda group: [FakeEP()])
        registry = PluginRegistry(entry_point_group="caketool.plugins")
        assert registry.get("model", "ext") is mod.Adapter

    def test_bad_entry_point_name(self, monkeypatch):
        class FakeEP:
            name = "noseparator"
            value = "x:y"

        monkeypatch.setattr("caketool.core.registry.entry_points", lambda group: [FakeEP()])
        registry = PluginRegistry(entry_point_group="caketool.plugins")
        with pytest.raises(PluginError, match="<kind>.<name>"):
            registry.names("model")
