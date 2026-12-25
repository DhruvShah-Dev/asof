import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def example():
    from asof.library import add_example
    from asof.store import Store
    s = Store()
    add_example(s)
    return s
