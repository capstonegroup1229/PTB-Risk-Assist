"""
Exact TreeSHAP (path-dependent, Lundberg et al. 2018, Algorithm 2) for scikit-learn tree ensembles.

Gives the same numbers as shap.TreeExplainer(model).shap_values(X) (default feature_perturbation="tree_path_dependent"),
but needs only numpy, so the desktop app does not have to ship the `shap` package and its numba/llvmlite dependencies.
Verified against shap in tests/test_core.py.
"""
import numpy as np


class _Tree:
    __slots__ = ("left", "right", "feature", "threshold", "cover", "value")

    def __init__(self, est, cls=1):
        t = est.tree_
        self.left = t.children_left.tolist()
        self.right = t.children_right.tolist()
        self.feature = t.feature.tolist()
        self.threshold = t.threshold.tolist()
        self.cover = t.weighted_n_node_samples.tolist()
        v = t.value[:, 0, :]
        self.value = (v[:, cls] / v.sum(1)).tolist()      # probability of `cls` at each node


def _tree_shap(tree, x, phi):
    left, right, feat, thr, cover, val = tree.left, tree.right, tree.feature, tree.threshold, tree.cover, tree.value

    def extend(d, z, o, w, pz, po, pi):
        l = len(d)
        d = d + [pi]; z = z + [pz]; o = o + [po]; w = w + [1.0 if l == 0 else 0.0]
        for i in range(l - 1, -1, -1):
            w[i + 1] += po * w[i] * (i + 1) / (l + 1)
            w[i] = pz * w[i] * (l - i) / (l + 1)
        return d, z, o, w

    def unwound_sum(z, o, w, i):
        l = len(w) - 1
        oi, zi = o[i], z[i]
        n = w[l]
        total = 0.0
        if oi != 0:
            for j in range(l - 1, -1, -1):
                tmp = n * (l + 1) / ((j + 1) * oi)
                total += tmp
                n = w[j] - tmp * zi * (l - j) / (l + 1)
        else:
            for j in range(l - 1, -1, -1):
                total += w[j] * (l + 1) / (zi * (l - j))
        return total

    def unwind(d, z, o, w, i):
        l = len(d) - 1
        oi, zi = o[i], z[i]
        w = w[:]
        n = w[l]
        for j in range(l - 1, -1, -1):
            if oi != 0:
                tmp = w[j]
                w[j] = n * (l + 1) / ((j + 1) * oi)
                n = tmp - w[j] * zi * (l - j) / (l + 1)
            else:
                w[j] = w[j] * (l + 1) / (zi * (l - j))
        d = d[:i] + d[i + 1:]; z = z[:i] + z[i + 1:]; o = o[:i] + o[i + 1:]
        return d, z, o, w[:l]

    def recurse(j, d, z, o, w, pz, po, pi):
        d, z, o, w = extend(d, z, o, w, pz, po, pi)
        if left[j] == -1:                                   # leaf
            for i in range(1, len(d)):
                phi[d[i]] += unwound_sum(z, o, w, i) * (o[i] - z[i]) * val[j]
            return
        f = feat[j]
        hot, cold = (left[j], right[j]) if x[f] <= thr[j] else (right[j], left[j])
        iz = io = 1.0
        if f in d:
            k = d.index(f)
            iz, io = z[k], o[k]
            d, z, o, w = unwind(d, z, o, w, k)
        rj = cover[j]
        recurse(hot, d, z, o, w, iz * cover[hot] / rj, io, f)
        recurse(cold, d, z, o, w, iz * cover[cold] / rj, 0.0, f)

    recurse(0, [], [], [], [], 1.0, 1.0, -1)


class TreeEnsembleExplainer:
    """SHAP values for the positive-class probability of a fitted RandomForestClassifier / ExtraTreesClassifier."""

    def __init__(self, model, cls=1):
        self.trees = [_Tree(e, cls) for e in model.estimators_]
        self.n_features = model.n_features_in_
        self.expected_value = float(np.mean([t.value[0] for t in self.trees]))

    def shap_values(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = np.zeros((len(X), self.n_features))
        for r, x in enumerate(X):
            phi = [0.0] * self.n_features
            xl = x.tolist()
            for t in self.trees:
                _tree_shap(t, xl, phi)
            out[r] = np.asarray(phi) / len(self.trees)
        return out
