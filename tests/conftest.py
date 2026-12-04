import pytest


@pytest.fixture
def minimal_config_dict():
    return {"name": "demo", "task": "binary", "data": {"target": "y"}}
