from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from sklearn.cluster import KMeans

BOOKS = 4
WORDS = 4
# Lexicographic order maps a row of four base-4 digits to one uint8.
ALL_CODES = np.array(list(product(range(WORDS), repeat=BOOKS)), dtype=np.uint8)
SHIFTS = np.arange(6, -1, -2, dtype=np.uint8)
EDGES = tuple(combinations(range(BOOKS), 2))
# Three distinct edges touching all four vertices of K4 form a tree.
TREES = tuple(
    tree
    for tree in combinations(range(len(EDGES)), BOOKS - 1)
    if len({vertex for e in tree for vertex in EDGES[e]}) == BOOKS
)


def pack(indices: np.ndarray) -> np.ndarray:
    return np.bitwise_or.reduce(indices.astype(np.uint8) << SHIFTS, axis=1)


def tree_indices(
    unary: np.ndarray, books: np.ndarray, edges: tuple[tuple[int, int], ...]
) -> np.ndarray:
    """Minimize the total cost by passing messages to the root."""
    neighbors = [[] for _ in range(BOOKS)]
    for left, right in edges:
        neighbors[left].append(right)
        neighbors[right].append(left)
    order = [0]
    parent = {0: -1}
    for node in order:
        for other in neighbors[node]:
            if other not in parent:
                parent[other] = node
                order.append(other)

    costs = unary.copy()
    best_child = {}
    for child in reversed(order[1:]):
        node = parent[child]
        interaction = 2 * books[node] @ books[child].T
        candidates = costs[:, child, None, :] + interaction[None, :, :]
        best_child[child] = candidates.argmin(axis=2)
        costs[:, node] += candidates.min(axis=2)

    rows = np.arange(len(costs))
    indices = np.empty((len(costs), BOOKS), dtype=np.uint8)
    indices[:, 0] = costs[:, 0].argmin(axis=1)
    for child in order[1:]:
        indices[:, child] = best_child[child][rows, indices[:, parent[child]]]
    return indices


@dataclass
class Quantizer:
    method: str
    books: np.ndarray
    edges: tuple[tuple[int, int], ...] = ()

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return self.books[np.arange(BOOKS), ALL_CODES[codes]].sum(axis=1)

    def encode(self, x: np.ndarray) -> np.ndarray:
        dots = (x @ self.books.reshape(BOOKS * WORDS, -1).T).reshape(
            len(x), BOOKS, WORDS
        )
        unary = (self.books**2).sum(axis=2) - 2 * dots
        if self.method == "product":
            return pack(unary.argmin(axis=2))
        if self.method == "tree":
            return pack(tree_indices(unary, self.books, self.edges))
        if self.method == "additive":
            # At eight bits, all 256 sums can be compared exactly.
            vectors = self.decode(np.arange(len(ALL_CODES)))
            costs = np.tile((vectors**2).sum(axis=1), (len(x), 1))
            for book in range(BOOKS):
                costs -= 2 * dots[:, book, :][:, ALL_CODES[:, book]]
            return costs.argmin(axis=1).astype(np.uint8)
        raise ValueError(f"Unknown quantizer: {self.method}")


def train_product(x: np.ndarray, seed: int) -> Quantizer:
    if x.ndim != 2 or x.shape[1] < BOOKS or len(x) < WORDS:
        raise ValueError(
            "Product quantization needs at least four rows and columns"
        )
    rng = np.random.default_rng(seed)
    books = np.zeros((BOOKS, WORDS, x.shape[1]))
    for book, dims in enumerate(np.array_split(np.arange(x.shape[1]), BOOKS)):
        kmeans = KMeans(
            n_clusters=WORDS,
            n_init=1,
            max_iter=100,
            random_state=int(rng.integers(2**31)),
        )
        kmeans.fit(x[:, dims])
        books[book][:, dims] = kmeans.cluster_centers_
    return Quantizer("product", books)


def fit_tree_books(gram: np.ndarray, rhs: np.ndarray) -> Quantizer:
    """Choose the tree and each dimension's edge at fixed training codes."""
    coefficients, gains = [], []
    for left, right in EDGES:
        columns = np.r_[
            left * WORDS : (left + 1) * WORDS,
            right * WORDS : (right + 1) * WORDS,
        ]
        pair_rhs = rhs[columns]
        pair_gram = gram[np.ix_(columns, columns)]
        fit = np.linalg.pinv(pair_gram, hermitian=True) @ pair_rhs
        coefficients.append(fit.reshape(2, WORDS, -1))
        # Explained sum of squares per coordinate at the least-squares optimum.
        gains.append((fit * pair_rhs).sum(axis=0))
    gains = np.array(gains)
    tree = max(TREES, key=lambda t: gains[list(t)].max(axis=0).sum())
    assignment = np.array(tree)[gains[list(tree)].argmax(axis=0)]
    books = np.zeros((BOOKS, WORDS, rhs.shape[1]))
    for edge in tree:
        dims = assignment == edge
        for end, vertex in enumerate(EDGES[edge]):
            books[vertex][:, dims] = coefficients[edge][end][:, dims]
    return Quantizer("tree", books, tuple(EDGES[e] for e in tree))


def refine(
    x: np.ndarray, initial: Quantizer, method: str, max_steps: int = 30
) -> tuple[Quantizer, list[float]]:
    """Alternate least-squares book fitting and exact training-set encoding."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    codes = initial.encode(x)
    history = [float(np.mean((x - initial.decode(codes)) ** 2))]
    for _ in range(max_steps):
        design = np.eye(WORDS)[ALL_CODES[codes]].reshape(len(x), BOOKS * WORDS)
        gram, rhs = design.T @ design, design.T @ x
        if method == "tree":
            model = fit_tree_books(gram, rhs)
        elif method == "additive":
            fit = np.linalg.pinv(gram, hermitian=True) @ rhs
            model = Quantizer(method, fit.reshape(BOOKS, WORDS, -1))
        else:
            raise ValueError(f"Cannot refine method: {method}")
        updated = model.encode(x)
        loss = float(np.mean((x - model.decode(updated)) ** 2))
        previous = history[-1]
        history.append(loss)
        if (
            np.array_equal(codes, updated)
            or previous - loss <= 1e-6 * previous
        ):
            break
        codes = updated
    return model, history
