import os
from pathlib import Path

import pytest

DATA_ROOT = Path(os.environ.get("PYARMA_DATA_ROOT", "P:\\"))
A2_ROOT = Path(os.environ.get("PYARMA_A2_ROOT",
                              r"D:\Program Files (x86)\Steam\steamapps\common\Arma 2 Operation Arrowhead"))


def data_path(*parts) -> Path:
    """Path below PYARMA_DATA_ROOT; skips the calling test if it is missing."""
    p = DATA_ROOT.joinpath(*parts)
    if not p.exists():
        pytest.skip(f"game data not available: {p}")
    return p


@pytest.fixture(scope="session")
def capraia_dir() -> Path:
    return data_path("ngs", "isoladicapraia")


@pytest.fixture(scope="session")
def capraia_tb(capraia_dir):
    from pyarma.core import tb
    return tb.load_project(capraia_dir)


@pytest.fixture(scope="session")
def capraia_wrp(capraia_dir):
    from pyarma.core import wrp
    return wrp.read_wrp(data_path("ngs", "isoladicapraia", "isoladicapraia.wrp"))
