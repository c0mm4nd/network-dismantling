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

from .. import registry as _registry

__all__ = _registry._names("directed")


def __getattr__(name: str):
    value = _registry._export("directed", name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
