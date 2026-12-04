import random
import subprocess
import sys

import numpy as np
import pytest

from caketool.core import (
    capture_environment,
    check_dependencies,
    git_info,
    import_object,
    require_dependencies,
    seed_everything,
)


class TestSeed:
    def test_reproducible(self):
        seed_everything(7)
        a = (random.random(), np.random.rand())
        seed_everything(7)
        assert (random.random(), np.random.rand()) == a

    @pytest.mark.parametrize("seed", [-1, 2**32])
    def test_out_of_range(self, seed):
        with pytest.raises(ValueError):
            seed_everything(seed)


class TestImportObject:
    def test_dotted(self):
        from sklearn.linear_model import LogisticRegression

        assert import_object("sklearn.linear_model.LogisticRegression") is LogisticRegression

    def test_colon(self):
        import json

        assert import_object("json:dumps") is json.dumps

    def test_nested_attribute(self):
        assert import_object("collections.OrderedDict.fromkeys") is not None

    def test_missing_dependency_inside_module_surfaces(self, monkeypatch, tmp_path):
        (tmp_path / "needs_missing.py").write_text("import no_such_dependency_xyz\nX = 1\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(ModuleNotFoundError, match="no_such_dependency_xyz"):
            import_object("needs_missing.X")

    def test_unknown(self):
        with pytest.raises(ImportError):
            import_object("no_such_top_level_xyz.Thing")


class TestDependencies:
    def test_hint_names_extra(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "xgboost", None)
        with pytest.raises(ImportError, match=r"pip install 'caketool\[xgboost\]'"):
            check_dependencies("xgboost")

    def test_decorator(self):
        @require_dependencies("no_such_pkg_xyz")
        def f():
            return 1

        with pytest.raises(ImportError, match="no_such_pkg_xyz"):
            f()

        @require_dependencies("json")
        def g():
            return 2

        assert g() == 2


class TestEnvironment:
    def test_snapshot(self):
        env = capture_environment()
        assert env["python"].count(".") == 2
        assert "numpy" in env["packages"]

    def test_git_outside_repo(self, tmp_path):
        assert git_info(tmp_path) is None

    def test_git_dirty(self, tmp_path):
        def git(*args):
            subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

        git("init", "-q")
        git("config", "user.email", "t@example.com")
        git("config", "user.name", "t")
        (tmp_path / "f.txt").write_text("a")
        git("add", "f.txt")
        git("commit", "-qm", "init")
        info = git_info(tmp_path)
        assert info is not None and len(info["sha"]) == 40 and info["dirty"] is False
        (tmp_path / "f.txt").write_text("b")
        assert git_info(tmp_path)["dirty"] is True
