"""Clustering analysis (PyTorch version).

Mirrors the original ``analysis/clustering.py``.
Analyses how RNN units are organised into functional clusters across tasks.
"""

from __future__ import division

import os
import numpy as np
import pickle

import torch

try:
    from ..network import Model
    from .. import tools
    from ... import task as _task
except ImportError:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from network import Model
    import tools
    import task as _task


# Kelly colours used in original
kelly_colors = [
    np.array([0.94901961, 0.95294118, 0.95686275]),
    np.array([0.13333333, 0.13333333, 0.13333333]),
    np.array([0.95294118, 0.76470588, 0.        ]),
    np.array([0.52941176, 0.3372549 , 0.57254902]),
    np.array([0.95294118, 0.51764706, 0.        ]),
    np.array([0.63137255, 0.79215686, 0.94509804]),
    np.array([0.74509804, 0.        , 0.19607843]),
    np.array([0.76078431, 0.69803922, 0.50196078]),
    np.array([0.51764706, 0.51764706, 0.50980392]),
    np.array([0.        , 0.53333333, 0.3372549 ]),
    np.array([0.90196078, 0.56078431, 0.6745098 ]),
    np.array([0.        , 0.40392157, 0.64705882]),
    np.array([0.97647059, 0.57647059, 0.4745098 ]),
    np.array([0.37647059, 0.30588235, 0.59215686]),
    np.array([0.96470588, 0.65098039, 0.        ]),
    np.array([0.70196078, 0.26666667, 0.42352941]),
    np.array([0.8627451 , 0.82745098, 0.        ]),
    np.array([0.53333333, 0.17647059, 0.09019608]),
    np.array([0.55294118, 0.71372549, 0.        ]),
    np.array([0.39607843, 0.27058824, 0.13333333]),
    np.array([0.88627451, 0.34509804, 0.13333333]),
    np.array([0.16862745, 0.23921569, 0.14901961]),
]


# ── Quantitative description of a clustering: graph modularity ────────
# Modularity scores how well a partition separates communities of a graph.
# We build a unit–unit similarity graph from the (normalised) variance
# profiles, then compute Newman's Q for a given label vector.  Q is high
# when units grouped together have above-chance similarity (dense intra-
# cluster edges).  Typical range [-0.5, 1]; >0.3 is considered meaningful.

def affinity_graph(X, method='rbf', n_neighbors=10, sigma=None):
    """Symmetric unit–unit affinity matrix from feature matrix X.

    Args:
        X:           [n_units, n_features] (normalised variance profiles).
        method:      'rbf' (Gaussian kernel) or 'knn' (binary kNN graph).
        n_neighbors: k for method='knn'.
        sigma:       RBF bandwidth; None → median pairwise distance.
    """
    from sklearn.metrics import pairwise_distances
    X = np.asarray(X, dtype=float)
    D = pairwise_distances(X)
    n = D.shape[0]
    if method == 'knn':
        kk = min(int(n_neighbors), n - 1)
        idx = np.argsort(D, axis=1)
        A = np.zeros((n, n))
        rows = np.repeat(np.arange(n), kk)
        cols = idx[:, 1:kk + 1].ravel()
        A[rows, cols] = 1.0
        A = np.maximum(A, A.T)                  # symmetrise
        np.fill_diagonal(A, 0.0)
    elif method == 'rbf':
        if sigma is None:
            iu = np.triu_indices(n, 1)
            sigma = float(np.median(D[iu]))
            if sigma <= 0:
                sigma = 1.0
        A = np.exp(-(D ** 2) / (2.0 * sigma ** 2))
        np.fill_diagonal(A, 0.0)
    else:
        raise ValueError("method must be 'rbf' or 'knn'")
    return A


def graph_modularity(labels, A):
    """Newman modularity Q of partition `labels` on weighted graph A.

    Q = (1/2m) Σ_ij [A_ij − k_i k_j / 2m] δ(c_i, c_j),
    with k_i = Σ_j A_ij and 2m = Σ_i k_i.
    """
    labels = np.asarray(labels)
    A = np.asarray(A, dtype=float)
    deg = A.sum(axis=1)
    m2 = deg.sum()                              # 2m
    if m2 <= 0:
        return 0.0
    same = labels[:, None] == labels[None, :]
    B = A - np.outer(deg, deg) / m2
    return float((B * same).sum() / m2)


def modularity_score(X, labels, method='rbf', n_neighbors=10, sigma=None):
    """Convenience: build a graph from X and return modularity of labels."""
    A = affinity_graph(X, method, n_neighbors, sigma)
    return graph_modularity(labels, A)


class Analysis:
    """Clustering analysis of RNN unit functional profiles.

    Args:
        model_dir:              str, path to model directory.
        data_type:              'rule' or 'epoch'.
        normalization_method:   'max', 'sum', or 'none'.
    """

    def __init__(self, model_dir, data_type,
                 normalization_method='max', max_n_clusters=None,
                 modularity_method='knn', modularity_neighbors=10):
        """Args:
            max_n_clusters: int or None. Upper bound (inclusive) of the k
                scan (step 1). None → legacy default range(2, min(30, n)),
                i.e. k in 2..min(30, n)-1.
            modularity_method: 'knn' (sparse, default) or 'rbf' (dense) graph
                construction for the modularity Q score.  A dense RBF graph is
                nearly complete, so Q collapses to ~0 and is uninformative;
                the sparse kNN graph is the appropriate choice.
            modularity_neighbors: k for modularity_method='knn'.
        """
        hp = tools.load_hp(model_dir)

        # Load pre-computed variance
        fname = os.path.join(
            model_dir, 'variance_' + data_type + '.pkl')
        res = tools.load_pickle(fname)
        h_var_all_ = res['h_var_all']
        self.keys = res['keys']

        # Filter active units
        ind_active = np.where(h_var_all_.sum(axis=1) > 1e-3)[0]
        h_var_all = h_var_all_[ind_active, :]

        # Normalise
        if normalization_method == 'sum':
            h_normvar_all = (h_var_all.T / np.sum(h_var_all, axis=1)).T
        elif normalization_method == 'max':
            h_normvar_all = (h_var_all.T / np.max(h_var_all, axis=1)).T
        elif normalization_method == 'none':
            h_normvar_all = h_var_all
        else:
            raise NotImplementedError()

        # Clustering
        from sklearn.cluster import KMeans
        from sklearn import metrics

        X = h_normvar_all
        if max_n_clusters is None:
            # Legacy default: k in 2..min(30, n)-1
            n_clusters_range = range(2, min(30, X.shape[0]))
        else:
            # Full-resolution scan (step 1) up to the requested bound.
            # k cannot exceed n-1 (each unit in its own cluster).
            hi = min(int(max_n_clusters), X.shape[0] - 1)
            n_clusters_range = range(2, hi + 1)

        scores = []
        labels_list = []
        for n_cluster in n_clusters_range:
            clustering = KMeans(n_cluster, algorithm='lloyd',
                                n_init=20, random_state=0)
            clustering.fit(X)
            labels = clustering.labels_
            score = metrics.silhouette_score(X, labels)
            scores.append(score)
            labels_list.append(labels)

        scores = np.array(scores)

        # ── Modularity of every partition on a shared unit similarity graph ──
        A = affinity_graph(X, method=modularity_method,
                           n_neighbors=modularity_neighbors)
        modularity_scores = np.array(
            [graph_modularity(lab, A) for lab in labels_list])

        # Choose best n_clusters by silhouette
        if data_type == 'rule':
            best_idx = np.argmax(scores)
        else:
            best_idx = np.argmax(scores)

        self.n_cluster = list(n_clusters_range)[best_idx]
        self.labels = labels_list[best_idx]
        self.scores = scores
        # Modularity: value at best-silhouette k, and the argmax over k
        self.affinity = A
        self.modularity_method = modularity_method
        self.modularity_neighbors = modularity_neighbors
        self.modularity_scores = modularity_scores
        self.modularity = float(modularity_scores[best_idx])
        self.best_modularity_idx = int(np.argmax(modularity_scores))
        self.best_modularity_k = list(n_clusters_range)[self.best_modularity_idx]
        self.n_clusters_range = list(n_clusters_range)
        self.labels_list = labels_list
        self.h_normvar_all = h_normvar_all
        self.ind_active = ind_active
        self.model_dir = model_dir
        self.hp = hp
        self.data_type = data_type

    # ── Plotting methods (simplified – full port possible later) ────

    def plot_example_unit(self):
        """Plot example unit variance profiles."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rule_name = _task.rule_name

        fs = 6
        n_example = min(9, self.h_normvar_all.shape[0])
        n_cols = 3
        n_rows = int(np.ceil(n_example / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(n_cols * 1.5, n_rows * 1.2))
        axes = np.atleast_1d(axes).flatten()

        for i in range(n_example):
            ax = axes[i]
            ax.bar(range(len(self.keys)),
                   self.h_normvar_all[i, :],
                   color='black', width=0.8)
            ax.set_xticks([])
            ax.tick_params(labelsize=fs)

        for i in range(n_example, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        tools.mkdir_p('figure')
        plt.savefig(os.path.join('figure', 'example_units.pdf'),
                    transparent=True)
        plt.close('all')

    def plot_variance(self):
        """Plot variance sorted by cluster."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        # Sort units by cluster label
        ind_sort = np.argsort(self.labels)
        X_sorted = self.h_normvar_all[ind_sort, :]

        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(X_sorted.T, aspect='auto', origin='lower',
                       cmap='viridis', interpolation='nearest')
        ax.set_xlabel('Unit (sorted by cluster)')
        ax.set_ylabel('Condition')
        plt.colorbar(im, ax=ax)
        plt.tight_layout()

        tools.mkdir_p('figure')
        plt.savefig(os.path.join('figure', 'cluster_variance.pdf'),
                    transparent=True)
        plt.close('all')

    def plot_2Dvisualization(self, method='PCA'):
        """2-D visualisation of cluster assignments."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        X = self.h_normvar_all
        labels = self.labels

        if method == 'PCA':
            from sklearn.decomposition import PCA
            model = PCA(n_components=2, random_state=0)
        elif method == 'MDS':
            from sklearn.manifold import MDS
            model = MDS(n_components=2, metric=True, random_state=0)
        elif method == 'tSNE':
            from sklearn.manifold import TSNE
            model = TSNE(n_components=2, init='pca',
                         verbose=1, method='exact',
                         learning_rate=100, perplexity=5,
                         random_state=0)
        else:
            raise ValueError('Unknown method: ' + method)

        X_2d = model.fit_transform(X)

        fig, ax = plt.subplots(figsize=(4, 4))
        for lbl in np.unique(labels):
            mask = labels == lbl
            color = kelly_colors[lbl % len(kelly_colors)]
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       color=color, s=20, label=str(lbl))
        ax.set_title(method)
        ax.legend(fontsize=5, loc='best', ncol=2)

        tools.mkdir_p('figure')
        plt.savefig(os.path.join('figure',
                    'cluster_2D_' + method + '.pdf'), transparent=True)
        plt.close('all')
