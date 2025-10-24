"""
VRP Optimizer Framework

A laptop-first, divide-and-conquer approach to solving large-scale CVRPTW
based on the methodology described in article.md.

Key principles:
- Intelligent clustering with capacity awareness
- Parallel atomic route optimization
- Memory-efficient caching
- Near-linear scaling on consumer hardware
"""

from .models import Stop, Package, Vehicle, Route, Cluster, Solution
from .config import OptimizerConfig
from .solver import VRPOptimizer

__all__ = [
    'Stop',
    'Package', 
    'Vehicle',
    'Route',
    'Cluster',
    'Solution',
    'OptimizerConfig',
    'VRPOptimizer',
]

