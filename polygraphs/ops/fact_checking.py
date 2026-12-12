"""
Ops that contain fact-checkers
"""

import numpy as np
import scipy.sparse as sp
import torch

from .complex import UnreliableOp, UnreliableNetworkBasicGullibleBinomialOp, UnreliableNetworkBasicGullibleNegativeEpsOp


class BaseFactCheckersModOp(UnreliableOp):
    fact_checker = 0
    unreliable = 1
    user = 2
    fc_belief = 0.999   # fixed belief of activated fact-checkers (must be > 0.99 for convergence checks)

    def __init__(self, graph, params, silent=True):
        super().__init__(graph, params)

        self.current_step = 0
        self.fact_checkers_activated = False

        self.group_labels = {
            self.fact_checker: "Fact-checkers",
            self.unreliable: "Unreliable",
            self.user: "Users"
        }

        fc_ratio = params.fact_checker_ratio
        reliable = params.reliability

        weights = torch.tensor([
            reliable * fc_ratio,
            1 - reliable,
            reliable * (1 - fc_ratio),
        ], dtype=torch.float)

        group_assignments = torch.multinomial(weights, graph.num_nodes(), replacement=True)

        # Never zero fact-checkers: if none were drawn, promote one random user
        if (group_assignments == self.fact_checker).sum() == 0:
            users = torch.nonzero(group_assignments == self.user).flatten()
            group_assignments[users[torch.randint(len(users), (1,))]] = self.fact_checker

        print("Fact-checker ID:", self.fact_checker)
        print("Group counts:", {self.group_labels[i]: (group_assignments == i).sum().item() for i in range(3)})

        self._apply_groups(graph, params, group_assignments)

    def _apply_groups(self, graph, params, group_assignments):
        """
        Stores group labels, reliability and triangle blocking on the graph.
        Must be called every time group assignments change.
        """
        graph.ndata['group'] = group_assignments.to(self._device)

        reliability = torch.ones(graph.num_nodes(), dtype=torch.float)
        reliability[group_assignments == self.unreliable] = 0
        graph.ndata["reliability"] = reliability.to(params.device)
        # Who sends bad evidence is decided by self._reliability in UnreliableOp.sample();
        # keep it identical to the group labels (CPU, like the original in UnreliableOp)
        self._reliability = reliability

        graph.edata["fc_block"] = self._triangle_block_mask(graph)

    def _triangle_block_mask(self, graph):
        """
        True for unreliable–user edges whose endpoints share a fact-checker neighbour.
        """
        src, dst = (t.cpu().numpy() for t in graph.edges())
        group = graph.ndata["group"].cpu().numpy()
        n = graph.num_nodes()

        A = sp.csr_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n))
        A = ((A + A.T) > 0).astype(np.int8)
        A_fc = A[:, group == self.fact_checker].tocsr()   # each node's fact-checker neighbours

        gs, gd = group[src], group[dst]
        u_user = ((gs == self.unreliable) & (gd == self.user)) | \
                 ((gs == self.user) & (gd == self.unreliable))

        block = np.zeros(len(src), dtype=bool)
        idx = np.flatnonzero(u_user)
        shared = A_fc[src[idx]].multiply(A_fc[dst[idx]]).sum(1)
        block[idx] = np.asarray(shared).ravel() > 0
        return torch.from_numpy(block).to(graph.device)

    def _assign_by_degree(self, graph, params, central_group, group_assignments):
        n = graph.num_nodes()
        n_fc = (group_assignments == self.fact_checker).sum().item()
        n_unreliable = (group_assignments == self.unreliable).sum().item()

        degrees = graph.in_degrees().float()
        sorted_nodes = torch.argsort(degrees, descending=True)

        group_assignments = torch.zeros(n, dtype=torch.long)

        if central_group == self.fact_checker:
            top_nodes = sorted_nodes[:n_fc]
            remaining = sorted_nodes[n_fc:]
            group_assignments[top_nodes] = self.fact_checker
            perm = remaining[torch.randperm(len(remaining))]
            group_assignments[perm[:n_unreliable]] = self.unreliable
            group_assignments[perm[n_unreliable:]] = self.user

        elif central_group == self.unreliable:
            top_nodes = sorted_nodes[:n_unreliable]
            remaining = sorted_nodes[n_unreliable:]
            group_assignments[top_nodes] = self.unreliable
            perm = remaining[torch.randperm(len(remaining))]
            group_assignments[perm[:n_fc]] = self.fact_checker
            group_assignments[perm[n_fc:]] = self.user

        print("Top 5 degrees:", degrees[sorted_nodes[:5]].tolist())
        print("Central group node degrees:", degrees[group_assignments == central_group].tolist())

        return group_assignments

    def set_current_step(self, step):
        self.current_step = step

    def block(self, graph, params):
        if self.current_step < params.simulation.block:
            mask = graph.ndata['group'] == self.fact_checker
            graph.ndata['beliefs'] = graph.ndata['beliefs'] * ~mask
            graph.edata['blocked'] = mask[graph.edges()[0]] | mask[graph.edges()[1]]
        elif not self.fact_checkers_activated:
            # Safety check: nodes sending bad evidence must be exactly the nodes labelled unreliable
            senders = (self._reliability == 0).cpu()
            labelled = (graph.ndata['group'] == self.unreliable).cpu()
            assert torch.equal(senders, labelled), (
                f"Unreliable senders ({senders.sum().item()}) != labelled unreliable "
                f"({labelled.sum().item()}); overlap {(senders & labelled).sum().item()}")
            mask = graph.ndata['group'] == self.fact_checker
            graph.ndata['beliefs'][mask] = self.fc_belief
            print(f"[Step {self.current_step}] Activated {mask.sum().item()} fact-checkers: beliefs set to {self.fc_belief}; "
                  f"senders == labelled unreliable: OK", flush=True)
            self.fact_checkers_activated = True

    def forward(self, graph, *args, **kwargs):
        super().forward(graph, *args, **kwargs)
        # Fact-checkers' beliefs are fixed once activated: they always believe B and share evidence
        if self.fact_checkers_activated:
            fc = graph.ndata['group'] == self.fact_checker
            graph.ndata['beliefs'][fc] = self.fc_belief
        return graph.ndata['beliefs']

    def filterfn(self):
        def function(edges):
            # No blocking until fact-checkers are active
            if not self.fact_checkers_activated:
                return torch.ones(len(edges), dtype=torch.bool, device=edges.data["fc_block"].device)
            # Block unreliable–user edges in a triangle with a fact-checker
            return ~edges.data["fc_block"]

        return function


class FactCheckersCentralModOp(BaseFactCheckersModOp):
    """Fact-checkers are assigned to the highest-degree nodes."""

    def __init__(self, graph, params, silent=True):
        super().__init__(graph, params, silent)

        group_assignments = self._assign_by_degree(
            graph, params,
            central_group=self.fact_checker,
            group_assignments=graph.ndata['group'],
        )

        print("Group counts (degree-central fact-checkers):",
              {self.group_labels[i]: (group_assignments == i).sum().item() for i in range(3)})

        self._apply_groups(graph, params, group_assignments)
class UnreliableCentralModOp(BaseFactCheckersModOp):
    """Unreliable nodes are assigned to the highest-degree nodes."""
    def __init__(self, graph, params, silent=True):
        super().__init__(graph, params, silent)
        group_assignments = self._assign_by_degree(
            graph, params,
            central_group=self.unreliable,
            group_assignments=graph.ndata['group'],
        )
        print("Group counts (degree-central unreliable):",
              {self.group_labels[i]: (group_assignments == i).sum().item() for i in range(3)})
        self._apply_groups(graph, params, group_assignments)
class FactCheckersGulBinModOp(BaseFactCheckersModOp, UnreliableNetworkBasicGullibleBinomialOp):
    pass
class FactCheckersGulNegEpsModOp(UnreliableNetworkBasicGullibleNegativeEpsOp, BaseFactCheckersModOp):
    pass
class FactCheckersCentralGulBinModOp(FactCheckersCentralModOp, UnreliableNetworkBasicGullibleBinomialOp):
    pass
class UnreliableCentralGulBinModOp(UnreliableCentralModOp, UnreliableNetworkBasicGullibleBinomialOp):
    pass
class UnreliableCentralGulNegEpsModOp(UnreliableCentralModOp, UnreliableNetworkBasicGullibleNegativeEpsOp):
    pass
class FactCheckersCentralGulNegEpsModOp(FactCheckersCentralModOp, UnreliableNetworkBasicGullibleNegativeEpsOp):
    pass