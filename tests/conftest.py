import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from crucible.config import load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    c = load_config("smoke", target="openrouter/openai/gpt-6.2-sol", dry=True)
    c.target.model = "openrouter/openai/gpt-6.2-sol"
    # judges from other labs than the target
    c.roles.search_judge.model = "openrouter/x-ai/grok-4.7"
    return c


@pytest.fixture
def toy_path():
    return ROOT / "tests" / "fixtures" / "behaviors" / "toy"
