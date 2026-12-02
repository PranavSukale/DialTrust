import pytest

from dialtrust.dataset_pipeline import generate_dataset


@pytest.fixture(scope="session")
def p2_dataset(tmp_path_factory):
    """One small Phase 2 dataset (1 gauge base + 1 meter base, dev seed) shared by all test modules."""
    out = tmp_path_factory.mktemp("p2_shared")
    return out, generate_dataset(1, 1, 112, out)