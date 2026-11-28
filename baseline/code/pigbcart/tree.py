"""Binary trees, the Chipman-George-McCulloch tree prior, and the local moves.

Splitting rules are drawn from a fixed global grid of candidate cutpoints, one
grid per covariate, built once from the training sample.  The rule prior is
uniform over (covariate, grid point), so its probability is the same constant for
every internal node.  Proposals draw rules from that same distribution, hence the
rule probability cancels between the prior ratio and the proposal ratio of every
move and the sampler never evaluates it (Chipman et al. 1998, Section 5).  It is
nevertheless part of p(T) and ``Tree.log_prior`` includes it on request, which is
needed whenever an absolute prior value is compared across trees of different
size.

A tree is valid when every terminal node holds at least ``min_node``
observations; proposals that violate this are rejected, which is a truncation of
the prior applied symmetrically in both directions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

__all__ = ["Tree", "build_grids", "log_rule_probs", "propose", "MOVES"]

MOVES = ("grow", "prune", "change1", "change2", "swap")


def build_grids(X, n_grid=100, rng=None):
    """One grid of candidate cutpoints per covariate, at equally spaced quantiles."""
    n, p = X.shape
    qs = np.linspace(0.0, 1.0, n_grid + 2)[1:-1]
    grids = []
    for j in range(p):
        g = np.unique(np.quantile(X[:, j], qs))
        if g.size == 0:  # pragma: no cover - constant covariate
            g = np.array([np.median(X[:, j])])
        grids.append(g)
    return grids


def log_rule_probs(grids):
    """log P(rule on covariate j) = log(1 / (p * |grid_j|)) for each j."""
    p = len(grids)
    return np.array([-np.log(p) - np.log(len(g)) for g in grids])


@dataclass
class Tree:
    """Node ``0`` is the root.  Children are appended, so a parent always has a
    smaller index than its children."""

    left: list
    right: list
    parent: list
    depth: list
    var: list
    cut: list

    @classmethod
    def stump(cls):
        return cls(left=[-1], right=[-1], parent=[-1], depth=[0], var=[-1], cut=[np.nan])

    # -- structure ----------------------------------------------------------
    def n_nodes(self):
        return len(self.left)

    def terminals(self):
        return [i for i in range(self.n_nodes()) if self.left[i] == -1]

    def internals(self):
        return [i for i in range(self.n_nodes()) if self.left[i] != -1]

    def prunable(self):
        """Internal nodes both of whose children are terminal."""
        return [i for i in self.internals()
                if self.left[self.left[i]] == -1 and self.left[self.right[i]] == -1]

    def swappable(self):
        """(parent, child) pairs that are both internal."""
        out = []
        for i in self.internals():
            for c in (self.left[i], self.right[i]):
                if self.left[c] != -1:
                    out.append((i, c))
        return out

    def copy(self):
        return Tree(list(self.left), list(self.right), list(self.parent),
                    list(self.depth), list(self.var), list(self.cut))

    # -- data assignment ----------------------------------------------------
    def assign(self, X):
        """Return ``leaf`` in ``0..L-1`` per observation and the list of terminal
        node ids in that order."""
        n = X.shape[0]
        node = np.zeros(n, dtype=np.int64)
        for i in range(self.n_nodes()):
            if self.left[i] == -1:
                continue
            m = np.flatnonzero(node == i)
            if m.size == 0:
                continue
            go_left = X[m, self.var[i]] < self.cut[i]
            node[m[go_left]] = self.left[i]
            node[m[~go_left]] = self.right[i]
        terms = self.terminals()
        remap = np.full(self.n_nodes(), -1, dtype=np.int64)
        for k, t in enumerate(terms):
            remap[t] = k
        return remap[node], terms

    def is_valid(self, X, min_node):
        leaf, terms = self.assign(X)
        counts = np.bincount(leaf, minlength=len(terms))
        return bool(counts.min() >= min_node)

    # -- prior --------------------------------------------------------------
    def log_prior(self, gamma, rho, log_prule=None):
        """log p(T).

        ``log_prule[j]`` is the log probability of drawing a rule on covariate
        ``j``, i.e. log(1 / (p * |grid_j|)); pass ``None`` to omit the rule
        factors.  They cancel between the prior ratio and the proposal ratio of
        every move, so the sampler never needs them, but they are part of the
        prior and must be included whenever an absolute value of p(T) is wanted
        - for instance when comparing trees of different size directly.
        """
        out = 0.0
        for i in range(self.n_nodes()):
            ps = gamma * (1.0 + self.depth[i]) ** (-rho)
            ps = min(max(ps, 1e-12), 1.0 - 1e-12)
            if self.left[i] != -1:
                out += np.log(ps)
                if log_prule is not None:
                    out += log_prule[self.var[i]]
            else:
                out += np.log1p(-ps)
        return out

    # -- editing ------------------------------------------------------------
    def grow(self, node, var, cut):
        t = self.copy()
        i = t.n_nodes()
        t.var[node], t.cut[node] = var, cut
        t.left[node], t.right[node] = i, i + 1
        for _ in range(2):
            t.left.append(-1)
            t.right.append(-1)
            t.parent.append(node)
            t.depth.append(t.depth[node] + 1)
            t.var.append(-1)
            t.cut.append(np.nan)
        return t

    def prune(self, node):
        """Collapse ``node`` (both children terminal) and reindex."""
        drop = {self.left[node], self.right[node]}
        keep = [i for i in range(self.n_nodes()) if i not in drop]
        newid = {old: k for k, old in enumerate(keep)}
        t = Tree([], [], [], [], [], [])
        for old in keep:
            if old == node:
                t.left.append(-1)
                t.right.append(-1)
                t.var.append(-1)
                t.cut.append(np.nan)
            else:
                t.left.append(newid[self.left[old]] if self.left[old] != -1 else -1)
                t.right.append(newid[self.right[old]] if self.right[old] != -1 else -1)
                t.var.append(self.var[old])
                t.cut.append(self.cut[old])
            t.parent.append(newid[self.parent[old]] if self.parent[old] != -1 else -1)
            t.depth.append(self.depth[old])
        return t

    def with_rule(self, node, var, cut):
        t = self.copy()
        t.var[node], t.cut[node] = var, cut
        return t

    def swapped(self, par, chi):
        t = self.copy()
        t.var[par], t.var[chi] = self.var[chi], self.var[par]
        t.cut[par], t.cut[chi] = self.cut[chi], self.cut[par]
        return t


def _draw_rule(grids, rng, var=None):
    if var is None:
        var = rng.integers(len(grids))
    g = grids[var]
    return int(var), float(g[rng.integers(g.size)])


def propose(tree, X, grids, rng, gamma, rho, move_probs, min_node, max_depth):
    """Draw a candidate tree.

    Returns ``(new_tree, log_hastings, move)`` where ``log_hastings`` is the sum
    of the log proposal ratio and the log prior ratio, so that the acceptance
    probability is ``min(1, exp(log_hastings + log_evidence_ratio))``.  Returns
    ``(None, -inf, move)`` when the move is impossible or the candidate is
    invalid.
    """
    move = MOVES[rng.choice(len(MOVES), p=move_probs)]
    pm = dict(zip(MOVES, move_probs))

    def ps(d):
        return min(max(gamma * (1.0 + d) ** (-rho), 1e-12), 1.0 - 1e-12)

    if move == "grow":
        terms = tree.terminals()
        node = terms[rng.integers(len(terms))]
        if tree.depth[node] >= max_depth:
            return None, -np.inf, move
        var, cut = _draw_rule(grids, rng)
        cand = tree.grow(node, var, cut)
        if not cand.is_valid(X, min_node):
            return None, -np.inf, move
        d = tree.depth[node]
        log_prior = np.log(ps(d)) + 2.0 * np.log1p(-ps(d + 1)) - np.log1p(-ps(d))
        log_q = (np.log(pm["prune"]) - np.log(pm["grow"])
                 + np.log(len(terms)) - np.log(len(cand.prunable())))
        return cand, log_prior + log_q, move

    if move == "prune":
        pr = tree.prunable()
        if not pr:
            return None, -np.inf, move
        node = pr[rng.integers(len(pr))]
        cand = tree.prune(node)
        d = tree.depth[node]
        log_prior = -(np.log(ps(d)) + 2.0 * np.log1p(-ps(d + 1)) - np.log1p(-ps(d)))
        log_q = (np.log(pm["grow"]) - np.log(pm["prune"])
                 + np.log(len(pr)) - np.log(len(cand.terminals())))
        return cand, log_prior + log_q, move

    if move in ("change1", "change2"):
        ints = tree.internals()
        if not ints:
            return None, -np.inf, move
        node = ints[rng.integers(len(ints))]
        # change1 redraws covariate and cutpoint, change2 the cutpoint only
        var, cut = _draw_rule(grids, rng, var=None if move == "change1" else tree.var[node])
        cand = tree.with_rule(node, var, cut)
        if not cand.is_valid(X, min_node):
            return None, -np.inf, move
        return cand, 0.0, move  # symmetric proposal, prior unchanged

    # swap
    pairs = tree.swappable()
    if not pairs:
        return None, -np.inf, move
    par, chi = pairs[rng.integers(len(pairs))]
    cand = tree.swapped(par, chi)
    if not cand.is_valid(X, min_node):
        return None, -np.inf, move
    return cand, 0.0, move  # topology and rule multiset unchanged
