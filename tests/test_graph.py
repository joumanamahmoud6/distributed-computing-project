"""Graph algorithms: sequential, multicore and distributed give the same results."""
import numpy as np
import pytest

from algorithms.graph import (bfs_sequential, csr_to_adjacency, degree_centrality_sequential,
                              edges_to_csr, pagerank_sequential)
from datasets.generators import generate_graph_data
from execution.distributed import run_graph_distributed
from execution.multiprocessing import run_graph_multicore


@pytest.fixture(scope="module")
def graph():
    G = generate_graph_data(600, 6, seed=3, powerlaw=True)
    indptr, indices = edges_to_csr(np.array(G.edges(), dtype=np.int64), 600)
    return G, indptr, indices, csr_to_adjacency(indptr, indices)


def test_csr_roundtrip_matches_networkx(graph):
    G, indptr, indices, adj = graph
    assert [len(a) for a in adj] == [d for _, d in G.degree()]


def test_sequential_pagerank_matches_networkx(graph):
    nx = pytest.importorskip("networkx")
    G, _, _, adj = graph
    ours = pagerank_sequential(adj, tolerance=1e-10)
    ref = nx.pagerank(G, alpha=0.85, tol=1e-10)
    assert np.allclose(ours, [ref[v] for v in G.nodes()], atol=1e-6)


def test_distributed_matches_sequential(graph):
    _, indptr, indices, adj = graph
    sources = [0, 1, 2, 3]
    out = run_graph_distributed(indptr, indices, sources, n_workers=2, chunk_size=100)
    r = out["results"]
    assert all(r["bfs"][s] == bfs_sequential(adj, s) for s in sources)
    assert np.allclose(r["pagerank"], pagerank_sequential(adj), atol=1e-9)
    assert np.allclose(r["degree"], degree_centrality_sequential(adj))
    assert out["summary"]["n_failed"] == 0


def test_multicore_matches_sequential(graph):
    _, indptr, indices, adj = graph
    sources = [0, 1, 2]
    out = run_graph_multicore(adj, sources, n_workers=2, chunk_size=100)["results"]
    assert all(out["bfs"][s] == bfs_sequential(adj, s) for s in sources)
    assert np.allclose(out["pagerank"], pagerank_sequential(adj), atol=1e-9)
    assert np.allclose(out["degree"], degree_centrality_sequential(adj))
