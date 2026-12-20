"""
Directed Network Dismantling Module

This module provides algorithms specifically designed for directed networks,
where edge directionality matters and must be preserved.

Key Differences from Undirected Networks:
- Uses random walk dynamics instead of diffusion
- Asymmetric transition matrices
- Different centrality measures (in-degree, out-degree, etc.)
- Directed path analysis

Available Algorithms:
- TAD ranks nodes by their participation in backward links across trophic levels.
- DNE (Directed Node Entanglement): Information flow-based dismantling for directed networks
"""

from .dne import DNE, DNE_MF
from .tad import TAD
from .strong_pair_greedy import StrongPairGreedy

__all__ = [
    "StrongPairGreedy",
    "TAD",
    "DNE",
    "DNE_MF",
]
