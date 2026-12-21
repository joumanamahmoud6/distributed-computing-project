"""K-Means: all three modes must give the same answer (and match scikit-learn)."""
import numpy as np
import pytest

from datasets.generators import generate_kmeans_data, make_chunks, make_initial_centers
from execution.distributed import run_kmeans_distributed
from execution.multiprocessing import run_kmeans_multicore
from execution.sequential import run_kmeans_sequential


@pytest.fixture(scope="module")
def data():
    X = generate_kmeans_data(6000, n_clusters=3, seed=7, skewed=False)
    return X, make_initial_centers(X, 3, seed=7)


def test_make_chunks_cover_data_exactly_once():
    for n, size in [(10_000, 1000), (10_007, 1000), (5, 1000), (1000, 1)]:
        chunks = make_chunks(n, size)
        assert sum(e - s for s, e in chunks) == n
        assert chunks[0][0] == 0 and chunks[-1][1] == n


def test_modes_agree(data):
    X, c0 = data
    seq = run_kmeans_sequential(X, c0)
    mc = run_kmeans_multicore(X, c0, n_workers=2, chunk_size=1000)
    dist = run_kmeans_distributed(X, c0, n_workers=2, chunk_size=1000)
    for other in (mc, dist):
        assert np.allclose(seq["centers"], other["centers"], atol=1e-8)
        assert seq["iterations"] == other["iterations"]
        assert np.isclose(seq["sse"], other["sse"], rtol=1e-9)
    assert dist["summary"]["n_failed"] == 0


def test_matches_scikit_learn(data):
    sklearn_cluster = pytest.importorskip("sklearn.cluster")
    X, c0 = data
    ours = run_kmeans_distributed(X, c0, n_workers=2, chunk_size=1500, tol=1e-9)
    ref = sklearn_cluster.KMeans(n_clusters=3, init=c0, n_init=1, tol=1e-12,
                                 max_iter=300, algorithm="lloyd").fit(X)
    assert np.allclose(ours["centers"], ref.cluster_centers_, atol=1e-4)
    assert np.isclose(ours["sse"], ref.inertia_, rtol=1e-4)
