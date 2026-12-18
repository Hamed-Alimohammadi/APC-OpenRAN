from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np


# Router links are represented canonically as (smaller_node, larger_node).
Link = Tuple[int, int]


@dataclass
class Topology:
    """Logical midhaul topology used by the split-selection environment.

    Attributes
    ----------
    nodes:
        Router identifiers.

    edges:
        Undirected router-to-router links.

    cu_router:
        Router where the CU is located.

    du_to_router:
        Router hosting each DU.

    ru_to_du:
        NumPy array mapping RU index to DU index. This remains an array for
        compatibility with the current environment code.

    du_to_path_nodes:
        Shortest router path from each DU's router to the CU router.

    du_to_path_links:
        Canonical links traversed by each DU-to-CU path.

    link_index:
        Maps each canonical link to an index in env.link_rem.

    midhaul_length:
        Physical/logical length assigned to each router link.

    links_to_du:
        DUs whose path traverses each link.

    links_to_ru:
        RUs whose DU-to-CU path traverses each link.
    """

    nodes: List[int]
    edges: List[Link]
    cu_router: int
    du_to_router: Dict[int, int]

    ru_to_du: np.ndarray

    du_to_path_nodes: Dict[int, List[int]]
    du_to_path_links: Dict[int, List[Link]]

    link_index: Dict[Link, int]
    midhaul_length: Dict[Link, float]

    links_to_du: Dict[Link, List[int]]
    links_to_ru: Dict[Link, List[int]]


def _canonical_link(a: int, b: int) -> Link:
    """Return one consistent representation for an undirected link."""
    return (a, b) if a < b else (b, a)


def build_default_topology(
    num_du: int = 10,
    ru_per_du: int = 10,
) -> Topology:
    """Build the intended five-router O-RAN midhaul topology.

    Router graph
    ------------
        1 ----- 2 ----- 4 (CU)
        |       |      /
        5 ----- 3 ----

    Edges:
        (1,2), (1,5), (2,3),
        (2,4), (3,4), (3,5)

    DU placement:
        Router 1: DU0, DU1
        Router 2: DU2, DU3, DU4
        Router 3: DU5, DU6
        Router 5: DU7, DU8
        Router 4: DU9 and CU

    Each DU uses the unweighted shortest-hop path to router 4. Link lengths are
    subsequently used by the environment's delay calculation.
    """
    if num_du != 10:
        raise ValueError(
            "The default five-router topology currently defines locations for "
            f"exactly 10 DUs, but num_du={num_du} was requested."
        )

    if ru_per_du <= 0:
        raise ValueError(
            f"ru_per_du must be positive, but received {ru_per_du}."
        )

    nodes: List[int] = [1, 2, 3, 4, 5]
    cu_router = 4

    # Store all undirected links canonically.
    edges: List[Link] = [
        _canonical_link(1, 2),
        _canonical_link(1, 5),
        _canonical_link(2, 4),
        _canonical_link(2, 3),
        _canonical_link(3, 5),
        _canonical_link(3, 4),
    ]

    midhaul_length: Dict[Link, float] = {
        _canonical_link(1, 2): 6.0,
        _canonical_link(1, 5): 5.0,
        _canonical_link(2, 3): 5.0,
        _canonical_link(2, 4): 4.0,
        _canonical_link(3, 4): 3.0,
        _canonical_link(3, 5): 4.0,
    }

    # DU placement at the router layer.
    du_to_router: Dict[int, int] = {
        0: 1,
        1: 1,
        2: 2,
        3: 2,
        4: 2,
        5: 3,
        6: 3,
        7: 5,
        8: 5,
        9: 4,
    }

    # Current env.py expects NumPy-array indexing:
    #     du = int(self.topo.ru_to_du[ru])
    num_ru = num_du * ru_per_du
    ru_to_du = np.repeat(
        np.arange(num_du, dtype=np.int32),
        ru_per_du,
    )

    if len(ru_to_du) != num_ru:
        raise RuntimeError(
            f"RU-to-DU mapping has {len(ru_to_du)} entries; expected {num_ru}."
        )

    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)

    du_to_path_nodes: Dict[int, List[int]] = {}
    du_to_path_links: Dict[int, List[Link]] = {}

    for du in range(num_du):
        source_router = du_to_router[du]

        # This selects the minimum-hop path. Link lengths are currently used
        # for propagation-delay calculation, not shortest-path selection.
        node_path = nx.shortest_path(
            graph,
            source=source_router,
            target=cu_router,
        )

        link_path = [
            _canonical_link(node_path[i], node_path[i + 1])
            for i in range(len(node_path) - 1)
        ]

        du_to_path_nodes[du] = list(node_path)
        du_to_path_links[du] = link_path

    # Deterministic ordering is important because env.link_rem uses these
    # integer indices.
    ordered_links = sorted(midhaul_length.keys())
    link_index: Dict[Link, int] = {
        link: index
        for index, link in enumerate(ordered_links)
    }

    links_to_du: Dict[Link, List[int]] = {
        link: []
        for link in ordered_links
    }

    for du, path_links in du_to_path_links.items():
        for link in path_links:
            links_to_du[link].append(du)

    links_to_ru: Dict[Link, List[int]] = {
        link: []
        for link in ordered_links
    }

    for ru in range(num_ru):
        du = int(ru_to_du[ru])

        for link in du_to_path_links[du]:
            links_to_ru[link].append(ru)

    return Topology(
        nodes=nodes,
        edges=edges,
        cu_router=cu_router,
        du_to_router=du_to_router,
        ru_to_du=ru_to_du,
        du_to_path_nodes=du_to_path_nodes,
        du_to_path_links=du_to_path_links,
        link_index=link_index,
        midhaul_length=midhaul_length,
        links_to_du=links_to_du,
        links_to_ru=links_to_ru,
    )