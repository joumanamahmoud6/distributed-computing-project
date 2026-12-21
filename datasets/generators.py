"""Data generation, saving/loading and chunking  (from Task 4 - Part 1).

Everything here is plain NumPy / NetworkX, so every execution mode
(sequential, multicore, distributed) uses exactly the same data.
"""
import os
import numpy as np
import networkx as nx

DATA_DIR = os.path.dirname(os.path.abspath(__file__))   # datasets/ folder
DATA_SOURCES = ("auto", "saved", "generate")


# ---------------------------------------------------------------- K-Means
def generate_kmeans_data(n_points, n_features=2, n_clusters=3, seed=42, skewed=True):
    rng = np.random.default_rng(seed)

    if skewed:
        proportions = 0.2 ** np.arange(n_clusters)   # uneven clusters
    else:
        proportions = np.ones(n_clusters)            # equal clusters
    proportions = proportions / proportions.sum()

    counts = (proportions * n_points).astype(int)
    counts[-1] = n_points - counts[:-1].sum()        # keep exactly n_points

    centers = rng.uniform(-100, 100, size=(n_clusters, n_features))
    stds = np.linspace(2, 20, n_clusters)

    parts = [rng.normal(centers[i], stds[i], size=(counts[i], n_features))
             for i in range(n_clusters)]
    data = np.vstack(parts)
    rng.shuffle(data)
    return data


def make_initial_centers(data, k, seed=42):
    """Same starting centers for all 3 modes, so results can be compared."""
    rng = np.random.default_rng(seed)
    return data[rng.choice(len(data), k, replace=False)]


def load_kmeans(size, skewed=False):
    """Load a saved dataset from datasets/ (made by the Task 4 notebook)."""
    name = f"km_{size}_skewed.npy" if skewed else f"km_{size}.npy"
    return np.load(os.path.join(DATA_DIR, name))


def kmeans_dataset_name(size, seed=42, n_clusters=3, n_features=2, skewed=False):
    """File name (without folder) of a K-Means dataset.
    The default parameters keep the ORIGINAL saved names (km_100000.npy, km_1000000_skewed.npy);
    any other parameter set gets its own name, so different datasets never overwrite each other."""
    base = f"km_{size}{'_skewed' if skewed else ''}"
    if seed == 42 and n_clusters == 3 and n_features == 2:
        return base + ".npy"
    return f"{base}_c{n_clusters}_f{n_features}_s{seed}.npy"


def load_or_generate_kmeans(size, seed=42, n_clusters=3, n_features=2, skewed=False,
                            source="auto", save=False):
    """Returns (data, origin).
    source = "auto"     : use the saved file if it exists, otherwise generate (default)
             "saved"    : the saved file must exist (FileNotFoundError otherwise)
             "generate" : always generate (the saved file is ignored)
    save   = True writes a freshly generated dataset to datasets/ (same .npy format).
    origin = "saved" or "generated"."""
    if source not in DATA_SOURCES:
        raise ValueError(f"source must be one of {DATA_SOURCES}")
    path = os.path.join(DATA_DIR, kmeans_dataset_name(size, seed, n_clusters, n_features, skewed))
    if source != "generate" and os.path.exists(path):
        return np.load(path), "saved"
    if source == "saved":
        raise FileNotFoundError(f"saved K-Means dataset not found: {path}")
    data = generate_kmeans_data(size, n_features=n_features, n_clusters=n_clusters,
                                seed=seed, skewed=skewed)
    if save:
        np.save(path, data)
    return data, "generated"


def get_kmeans_data(size, seed=42, n_clusters=3, skewed=False, n_features=2,
                    source="auto", save=False):
    """Use the saved file if it exists, otherwise generate (same seed -> same data)."""
    return load_or_generate_kmeans(size, seed, n_clusters, n_features, skewed, source, save)[0]


# ------------------------------------------------------------------ Graph
def generate_graph_data(n_nodes, avg_degree=10, seed=42, powerlaw=True):
    if powerlaw:        # a few nodes with a huge number of connections
        m = max(1, min(avg_degree // 2, n_nodes - 1))
        return nx.barabasi_albert_graph(n_nodes, m, seed=seed)
    # normal random graph: all nodes have about the same degree
    p = min(1.0, avg_degree / (n_nodes - 1)) if n_nodes > 1 else 0.0
    return nx.fast_gnp_random_graph(n_nodes, p, seed=seed)


def save_graph(G, name):
    # the number of nodes is saved too: nodes without edges are not in the edge list
    edges = np.array(G.edges(), dtype=np.int32)
    np.savez(os.path.join(DATA_DIR, f"{name}.npz"), edges=edges, n_nodes=G.number_of_nodes())


def load_graph(name):
    d = np.load(os.path.join(DATA_DIR, f"{name}.npz"))
    return d["edges"], int(d["n_nodes"])


def graph_dataset_name(n_nodes, avg_degree=10, powerlaw=True, seed=42):
    """Name (without .npz) of a graph dataset. Seed 42 keeps the ORIGINAL saved names
    (graph_20000n_deg10_random); other seeds get a suffix."""
    base = f"graph_{n_nodes}n_deg{avg_degree}_{'powerlaw' if powerlaw else 'random'}"
    return base if seed == 42 else f"{base}_s{seed}"


def load_or_generate_graph(n_nodes, avg_degree=10, seed=42, powerlaw=True,
                           source="auto", save=False):
    """Returns (edges, n_nodes, origin); same source/save rules as load_or_generate_kmeans.
    n_nodes always comes from the dataset itself, so nodes WITHOUT edges (isolated nodes)
    are kept and the node count is exact."""
    if source not in DATA_SOURCES:
        raise ValueError(f"source must be one of {DATA_SOURCES}")
    name = graph_dataset_name(n_nodes, avg_degree, powerlaw, seed)
    if source != "generate" and os.path.exists(os.path.join(DATA_DIR, f"{name}.npz")):
        edges, n = load_graph(name)
        return edges, n, "saved"
    if source == "saved":
        raise FileNotFoundError(f"saved graph dataset not found: {name}.npz")
    G = generate_graph_data(n_nodes, avg_degree, seed=seed, powerlaw=powerlaw)
    if save:
        save_graph(G, name)
    edges = np.array(G.edges(), dtype=np.int32).reshape(-1, 2)
    return edges, G.number_of_nodes(), "generated"


def degree_stats(G):
    d = np.array([deg for _, deg in G.degree()])
    return dict(min=int(d.min()), max=int(d.max()),
                mean=round(float(d.mean()), 2), std=round(float(d.std()), 2))


# --------------------------------------------------------------- Chunking
def make_chunks(n_items, chunk_size):
    """(start, end) ranges that cover the data exactly once."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [(s, min(s + chunk_size, n_items)) for s in range(0, n_items, chunk_size)]
