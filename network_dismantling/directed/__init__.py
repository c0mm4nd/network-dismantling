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
- DNE (Directed Node Entanglement): Information flow-based dismantling for directed networks
"""

from .dne import DNE, DNE_MF

__all__ = [
    "DNE",
    "DNE_MF",
]
