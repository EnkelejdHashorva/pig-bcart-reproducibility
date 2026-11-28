"""The PIG-BCART sampler and the three-step tree selection of Zhang et al.

One sweep (Algorithm 1 of the paper):

  1. propose a local tree move and accept or reject it, using the augmented node
     evidence with the current latents;
  2. draw the leaf parameters from their Gamma full conditionals;
  3. draw the latents from their GIG (or inverse Gaussian) full conditionals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tree import Tree, build_grids, propose, MOVES

__all__ = ["Chain", "fit", "select_tree", "FitResult"]


@dataclass
class FitResult:
    tree: Tree
    leaf_model: object
    params: dict
    dic: float
    log_evidence: float
    n_leaves: int
    accept_rate: dict
    trace_dic: np.ndarray
    trace_leaves: np.ndarray
    diagnostics: dict = field(default_factory=dict)


def _total_log_evidence(leaf_model, tree, X, N, v, state):
    leaf, terms = tree.assign(X)
    L = len(terms)
    return float(np.sum(leaf_model.node_log_evidence(leaf, L, N, v, state))), leaf, L


class Chain:
    """One MCMC chain at a fixed tree prior."""

    def __init__(self, leaf_model, X, N, v, grids, gamma, rho, rng,
                 move_probs=(0.2, 0.2, 0.2, 0.2, 0.2), min_node=20, max_depth=6,
                 init_tree=None):
        self.lm = leaf_model
        self.X, self.N, self.v = X, N, v
        self.grids = grids
        self.gamma, self.rho = gamma, rho
        self.rng = rng
        self.move_probs = np.asarray(move_probs, dtype=float)
        self.move_probs /= self.move_probs.sum()
        self.min_node, self.max_depth = min_node, max_depth

        # Starting from the stump is the usual choice, but it makes the search a
        # confounder when several leaf models are compared: a chain must propose a
        # good cut out of |grid| x p candidates by luck, and two models that differ
        # only in the leaf law can end at partitions of very different sizes for
        # that reason alone.  ``init_tree`` starts every model at a common tree.
        self.tree = Tree.stump() if init_tree is None else init_tree.copy()
        if init_tree is not None and not self.tree.is_valid(X, min_node):
            self.tree = Tree.stump()
        self.state = leaf_model.init_state(N, v, rng)
        self.cur_prior = self.tree.log_prior(gamma, rho)
        leaf, terms = self.tree.assign(X)
        L = len(terms)
        # DEFECT-1 FIX.  The stored current evidence must be the evidence of the
        # current tree *under the latent state the next tree move will condition
        # on*.  Computing it before the initialising Gibbs sweep (as the archived
        # code did) leaves ``cur_ev`` evaluated at ``init_state`` while the first
        # proposal in ``step`` is evaluated at the post-Gibbs state, so the first
        # Metropolis ratio of every chain and every restart compares two evidences
        # taken at different latents.  ``node_log_evidence`` draws no random
        # numbers, so moving it after ``gibbs`` leaves the RNG stream untouched:
        # the only thing that changes is the value compared in the first move.
        self.state = self.lm.gibbs(leaf, L, N, v, self.state, rng)
        self.cur_ev = float(np.sum(self.lm.node_log_evidence(leaf, L, N, v, self.state)))
        self.accepted = {m: 0 for m in MOVES}
        self.attempted = {m: 0 for m in MOVES}
        # Metropolis moves on the shape: (proposals, accepted, proposals outside the
        # truncation range, which are rejected).  Zero for leaves without such moves.
        self.shape_mh = np.zeros(3, dtype=np.int64)
        self._count_shape_mh()

    def _count_shape_mh(self):
        rec = self.state.get("shape_mh")
        if rec is not None:
            self.shape_mh += np.asarray(rec, dtype=np.int64)

    def step(self):
        cand, log_h, move = propose(self.tree, self.X, self.grids, self.rng,
                                    self.gamma, self.rho, self.move_probs,
                                    self.min_node, self.max_depth)
        self.attempted[move] += 1
        if cand is not None and np.isfinite(log_h):
            new_ev, leaf_new, L_new = _total_log_evidence(self.lm, cand, self.X,
                                                          self.N, self.v, self.state)
            log_alpha = log_h + new_ev - self.cur_ev
            if np.log(self.rng.random()) < log_alpha:
                self.tree = cand
                self.cur_ev = new_ev
                self.accepted[move] += 1
                changed = True
            else:
                changed = False
        else:
            changed = False
        # The leaf parameters were integrated out of the tree move.  Whether the
        # tree changed decides how the shape may be refreshed: after a change the
        # stored tau is stale and must not be conditioned upon (van Dyk & Park 2008).
        self.state["tree_changed"] = changed

        leaf, terms = self.tree.assign(self.X)
        L = len(terms)
        # recompute the evidence: the latents about to be drawn change it
        self.state = self.lm.gibbs(leaf, L, self.N, self.v, self.state, self.rng)
        self._count_shape_mh()
        self.cur_ev = float(np.sum(self.lm.node_log_evidence(leaf, L, self.N,
                                                             self.v, self.state)))
        return leaf, L

    def current_dic(self, leaf, L):
        D, qD, par = self.lm.dic(leaf, L, self.N, self.v, self.state)
        return float(D.sum() + 2.0 * qD.sum()), par


def fit(leaf_model, X, N, v, *, gamma=0.95, rho=1.0, n_sweep=2000, n_burn=300,
        restarts=3, rng=None, grids=None, min_node=20, max_depth=6,
        move_probs=(0.2, 0.2, 0.2, 0.2, 0.2), n_grid=100, keep_trace=True,
        dic_every=10, init_tree=None):
    """Run ``restarts`` chains and return the visited tree with the lowest DIC."""
    rng = np.random.default_rng() if rng is None else rng
    if grids is None:
        grids = build_grids(X, n_grid=n_grid)

    best = None
    trace_dic, trace_leaves = [], []
    acc_tot = {m: 0 for m in MOVES}
    att_tot = {m: 0 for m in MOVES}
    shape_mh = np.zeros(3, dtype=np.int64)

    for _ in range(restarts):
        ch = Chain(leaf_model, X, N, v, grids, gamma, rho, rng,
                   move_probs=move_probs, min_node=min_node, max_depth=max_depth,
                   init_tree=init_tree)
        for s in range(n_sweep):
            leaf, L = ch.step()
            if s >= n_burn and (s - n_burn) % dic_every == 0:
                dic, par = ch.current_dic(leaf, L)
                if keep_trace:
                    trace_dic.append(dic)
                    trace_leaves.append(L)
                if best is None or dic < best[0]:
                    best = (dic, ch.tree.copy(), {k: (vv.copy() if isinstance(vv, np.ndarray) else vv)
                                                  for k, vv in par.items()},
                            ch.cur_ev, L)
        for m in MOVES:
            acc_tot[m] += ch.accepted[m]
            att_tot[m] += ch.attempted[m]
        shape_mh += ch.shape_mh

    dic, tree, par, ev, L = best
    rates = {m: (acc_tot[m] / att_tot[m] if att_tot[m] else np.nan) for m in MOVES}
    out = FitResult(tree=tree, leaf_model=leaf_model, params=par, dic=dic,
                    log_evidence=ev, n_leaves=L, accept_rate=rates,
                    trace_dic=np.asarray(trace_dic), trace_leaves=np.asarray(trace_leaves))
    out.diagnostics["shape_mh"] = {"proposals": int(shape_mh[0]), "accepted": int(shape_mh[1]),
                                   "outside": int(shape_mh[2])}
    return out


# tree priors targeting 3, 4 and 5 terminal nodes (Table 5.2 of the thesis)
SIZE_PRIORS = {3: (0.95, 17.0), 4: (0.99, 15.0), 5: (0.99, 12.0)}


def select_tree(leaf_model, X, N, v, *, sizes=(3, 4, 5), rng=None, init_trees=None, **kw):
    """The three-step procedure: run the chain at each target size, keep the best
    tree within each size, then choose across sizes by DIC.  ``init_trees`` maps a
    target size to the tree the chain starts from (see ``Chain``); sizes not in it
    start from the stump."""
    rng = np.random.default_rng() if rng is None else rng
    grids = kw.pop("grids", None)
    if grids is None:
        grids = build_grids(X, n_grid=kw.get("n_grid", 100))
    init_trees = init_trees or {}
    results = {}
    for s in sizes:
        g, r = SIZE_PRIORS[s]
        results[s] = fit(leaf_model, X, N, v, gamma=g, rho=r, rng=rng, grids=grids,
                         init_tree=init_trees.get(s), **kw)
    best = min(results.values(), key=lambda f: f.dic)
    best.diagnostics["by_size"] = {s: results[s].dic for s in sizes}
    best.diagnostics["shape_mh"] = {
        k: int(sum(results[s].diagnostics.get("shape_mh", {}).get(k, 0) for s in sizes))
        for k in ("proposals", "accepted", "outside")}
    return best
