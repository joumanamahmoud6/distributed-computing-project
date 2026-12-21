"""Graph processing: BFS, PageRank, Degree Centrality.

PART 1 - member code from graph_processing_no_dask.ipynb (adjacency-list version,
         used by the sequential and multicore modes). Copied as written.
PART 2 - chunk tasks from Task 4 (CSR version). These are the SAME algorithms but
         work on one chunk, so the distributed mode (and the schedulers) can use them.
"""
import numpy as np
from collections import deque


# =====================================================================
# PART 1 - sequential algorithms (graph member)
# =====================================================================
def prepare_graph(input_graph):
    if hasattr(input_graph, "nodes"):
        nodes = list(input_graph.nodes())
        node_map = {node: i for i, node in enumerate(nodes)}
        adjacency = [[] for _ in nodes]

        for u, v in input_graph.edges():
            adjacency[node_map[u]].append(node_map[v])
            if not input_graph.is_directed():
                adjacency[node_map[v]].append(node_map[u])
        return adjacency

    adjacency = [list(set(neighbors)) for neighbors in input_graph]
    return adjacency


def split_into_chunks(data, chunk_size):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")
    chunks = []
    for i in range(0, len(data), chunk_size):
        chunks.append(data[i:i + chunk_size])
    return chunks


def bfs_sequential(graph, source):
    num_nodes = len(graph)
    distances = [-1] * num_nodes
    distances[source] = 0
    queue = deque([source])

    while queue:
        current = queue.popleft()
        for neighbor in graph[current]:
            if distances[neighbor] == -1:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    return distances


def pagerank_sequential(graph, damping=0.85, max_iterations=100, tolerance=1e-6,
                        stop_requested=None):
    n = len(graph)

    if n == 0:
        return np.array([])
    ranks = np.ones(n) / n

    for iteration in range(max_iterations):
        if stop_requested and stop_requested():
            raise RuntimeError("Graph processing stopped by the user")
        new_ranks = np.ones(n) * (1 - damping) / n
        dangling_sum = 0
        for node in range(n):
            if len(graph[node]) == 0:
                dangling_sum += ranks[node]
        new_ranks += damping * dangling_sum / n

        for node in range(n):
            degree = len(graph[node])
            if degree > 0:
                contribution = damping * ranks[node] / degree
                for neighbor in graph[node]:
                    new_ranks[neighbor] += contribution
        difference = np.sum(np.abs(new_ranks - ranks))
        ranks = new_ranks

        if difference < tolerance:
            break
    return ranks


def degree_centrality_sequential(graph):
    n = len(graph)
    centrality = []

    for node in range(n):
        degree = len(graph[node])
        if n > 1:
            value = degree / (n - 1)
        else:
            value = 0
        centrality.append(value)
    return centrality


# =====================================================================
# PART 2 - CSR format + chunk tasks (Task 4)
# =====================================================================
def edges_to_csr(edges, n_nodes):
    """Edge list -> CSR arrays (indptr, indices); every edge in both directions."""
    edges = np.asarray(edges).reshape(-1, 2).astype(np.int64, copy=False)   # also OK for 0 edges
    both = np.vstack([edges, edges[:, ::-1]])
    both = both[np.argsort(both[:, 0], kind="stable")]
    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(both[:, 0], minlength=n_nodes), out=indptr[1:])
    return indptr, both[:, 1].copy()


def csr_to_adjacency(indptr, indices):
    """CSR -> adjacency lists (the format PART 1 uses)."""
    return [indices[indptr[u]:indptr[u + 1]].tolist() for u in range(len(indptr) - 1)]


def adjacency_to_csr(adjacency):
    """Adjacency lists (PART 1 format) -> CSR arrays (indptr, indices)."""
    indptr = np.zeros(len(adjacency) + 1, dtype=np.int64)
    np.cumsum([len(a) for a in adjacency], out=indptr[1:])
    indices = np.fromiter((v for a in adjacency for v in a), dtype=np.int64, count=int(indptr[-1]))
    return indptr, indices


def pagerank_task(chunk, shared):
    """Push step for nodes start..end-1: every node sends damping*rank/degree to its
    neighbours. Returns the partial rank array (size n). The cost grows with the number
    of edges in the chunk, so hub chunks are heavier.
    shared needs: indptr, indices, ranks, damping."""
    s, e = chunk
    indptr, indices = shared["indptr"], shared["indices"]
    ranks, damping = shared["ranks"], shared["damping"]
    partial = np.zeros(len(ranks))
    for node in range(s, e):
        a, b = indptr[node], indptr[node + 1]
        degree = b - a
        if degree > 0:
            contribution = damping * ranks[node] / degree
            for neighbor in indices[a:b].tolist():
                partial[neighbor] += contribution
    return partial


def combine_pagerank(partials, ranks, indptr, damping=0.85):
    """Main-process part of one PageRank iteration:
    teleport + dangling nodes + the partial arrays returned by the chunks."""
    n = len(ranks)
    new_ranks = np.full(n, (1 - damping) / n)
    new_ranks += damping * ranks[np.diff(indptr) == 0].sum() / n   # dangling nodes
    for p in partials:
        new_ranks += p
    return new_ranks


def pagerank_iterate(run_round, indptr, damping=0.85, max_iterations=100, tolerance=1e-6,
                     stop_requested=None):
    """PageRank loop independent of HOW a round runs.
    run_round(ranks) must return the list of partial arrays (one per chunk).
    Returns (ranks, iterations)."""
    n = len(indptr) - 1
    ranks = np.ones(n) / n
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        if stop_requested and stop_requested():
            raise RuntimeError("Graph processing stopped by the user")
        partials = run_round(ranks)
        new_ranks = combine_pagerank(partials, ranks, indptr, damping)
        difference = np.sum(np.abs(new_ranks - ranks))
        ranks = new_ranks
        if difference < tolerance:
            break
    return ranks, iterations


def bfs_task(chunk, shared):
    """chunk = a slice of shared["sources"]. Returns {source: list of distances}.
    shared needs: indptr, indices, sources."""
    s, e = chunk
    indptr, indices = shared["indptr"], shared["indices"]
    n = len(indptr) - 1
    out = {}
    for source in shared["sources"][s:e]:
        dist = [-1] * n
        dist[source] = 0
        queue = deque([source])
        while queue:
            cur = queue.popleft()
            for nb in indices[indptr[cur]:indptr[cur + 1]].tolist():
                if dist[nb] == -1:
                    dist[nb] = dist[cur] + 1
                    queue.append(nb)
        out[source] = dist
    return out


def degree_task(chunk, shared):
    """Degree centrality for nodes start..end-1 -> [(node, centrality), ...].
    shared needs: indptr."""
    s, e = chunk
    indptr = shared["indptr"]
    n = len(indptr) - 1
    return [(v, (indptr[v + 1] - indptr[v]) / (n - 1) if n > 1 else 0)
            for v in range(s, e)]
