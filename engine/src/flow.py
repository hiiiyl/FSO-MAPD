"""Zhang et al. (AAMAS 2026), spatial Flow–Avg Waiting on the common executor."""
from collections import defaultdict, deque
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix

from district import ServiceDemand


class StreetGraph:
    def __init__(self, network):
        cells = [(int(x), int(y)) for y, x in np.argwhere(~network.mask)]
        self.index = {point: i for i, point in enumerate(cells)}
        streets = [(p, q) for p in cells for q in network.successors(p)]
        self.edge_id = {edge: i for i, edge in enumerate(streets)}
        self.tails = [self.index[p] for p, q in streets]
        self.heads = [self.index[q] for p, q in streets]

    def disk(self, site):
        x, y = site
        return [self.index[p] for p in (site, (x+1,y), (x-1,y), (x,y+1), (x,y-1))
                if p in self.index]


class WaitHistory:
    def __init__(self, graph):
        self.graph = graph
        self.waits = np.zeros(len(graph.tails))
        self.traversals = np.zeros_like(self.waits)
        self.previous = None

    def observe(self, positions):
        if self.previous is None:
            self.held = np.zeros(len(positions), dtype=int)
        else:
            self.waits *= .9
            self.traversals *= .9
            for i, (p, q) in enumerate(zip(self.previous, positions)):
                if p == q:
                    self.held[i] += 1
                    continue
                arc = self.graph.edge_id.get((p, q))
                if arc is not None:
                    self.waits[arc] += self.held[i]
                    self.traversals[arc] += 1
                self.held[i] = 0
        self.previous = tuple(positions)

    def edge_costs(self):
        return 1. + np.divide(self.waits, self.traversals, out=np.zeros_like(self.waits),
                              where=self.traversals > 0)


def solve_flow(graph, starts, entries, multiplicities, edge_costs):
    """Solve the spatial transshipment LP and extract distinguishable unit paths.

    Each entry list names all legal cells of a pickup's service region. The
    corresponding pickup node has one unit of sink capacity per pending order.
    """
    count = min(len(starts), sum(multiplicities))
    if not count:
        return [], 0.
    cells = len(graph.index)
    source = cells + len(entries)
    sink = source + 1
    tails, heads = list(graph.tails), list(graph.heads)
    capacities = [count] * len(tails)
    source_arcs = []
    for cell in starts:
        source_arcs.append(len(tails))
        tails.append(source)
        heads.append(cell)
        capacities.append(1)
    for j, region in enumerate(entries):
        task_node = cells + j
        for cell in region:
            tails.append(cell)
            heads.append(task_node)
            capacities.append(count)
        tails.append(task_node)
        heads.append(sink)
        capacities.append(multiplicities[j])
    arcs = np.arange(len(tails))
    ones = np.ones(len(tails))
    incidence = coo_matrix((np.r_[ones, -ones], (np.r_[tails, heads], np.r_[arcs, arcs])),
                           shape=(sink+1, len(tails))).tocsc()
    supply = np.zeros(sink+1)
    supply[source], supply[sink] = count, -count
    costs = np.zeros(len(tails))
    costs[:len(edge_costs)] = edge_costs
    # Network incidence and integer capacities give integral basic solutions.
    # Specify one HiGHS thread per mission worker to avoid oversubscription.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=OptimizeWarning)
        solution = linprog(costs, A_eq=incidence, b_eq=supply,
                           bounds=np.column_stack((np.zeros(len(tails)), capacities)),
                           method="highs-ds", options={"threads": 1})
    if not solution.success:
        raise RuntimeError(solution.message)
    flow = np.rint(solution.x).astype(int)
    if np.max(np.abs(flow - solution.x)) > 1.e-6 or np.any(incidence @ flow != supply):
        raise ArithmeticError("nonintegral or unbalanced spatial assignment")
    outgoing = defaultdict(list)
    for arc in np.flatnonzero(flow):
        outgoing[tails[arc]].append(arc)
    matches = []
    for i, arc in enumerate(source_arcs):
        if flow[arc] == 0:
            continue
        node = heads[arc]
        while node < cells:
            choices = outgoing[node]
            while choices and flow[choices[-1]] == 0:
                choices.pop()
            if not choices:
                raise ArithmeticError("positive path did not reach a pickup")
            edge = choices[-1]
            flow[edge] -= 1
            node = heads[edge]
        matches.append((i, node-cells))
    if len(matches) != count:
        raise ArithmeticError("incomplete spatial matching")
    return matches, float(solution.fun)


class FlowAllocator:
    def __init__(self, network):
        self.graph = StreetGraph(network)
        self.history = WaitHistory(self.graph)

    def allocate(self, buildings, positions, idle, pending):
        self.history.observe(positions)
        if not idle or not pending:
            return []
        orders = defaultdict(deque)
        for key in sorted(pending):
            orders[pending[key]].append(key)
        sites = sorted(orders)
        matches, _ = solve_flow(self.graph, [self.graph.index[positions[i]] for i in idle],
                                [self.graph.disk(p) for p in sites], [len(orders[p]) for p in sites],
                                self.history.edge_costs())
        return [(idle[i], orders[sites[j]].popleft()) for i, j in matches]


class Demand(ServiceDemand):
    def __init__(self, tape):
        super().__init__(tape)
        self.allocator = FlowAllocator(tape.net)


FlowDemand = Demand
