"""
SuperFlex network, vendored for inference (MIT, © 2026 Gabriel Tavernini; see LICENSE).

Preprocessing, the runner and quality metrics are in `dsqvla.decomposition.superflex_utils`.
"""
from dsqvla.decomposition.superflex.model import load_superflex, SuperFlex

__all__ = ['load_superflex', 'SuperFlex']
