"""
Article-based VRP Solver

Implements the methodology from article.md:
- Divide-and-conquer approach with intelligent clustering
- Capacity-aware, density-driven grouping
- Neighbor-aware rebalancing
- Parallel atomic route optimization
- Near-linear scaling on consumer hardware

This solver uses the vrp_optimizer framework to solve CVRPTW problems
efficiently on laptop hardware.
"""

import logging
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).parent.parent))
from robin_logistics import LogisticsEnvironment
from vrp_optimizer import VRPOptimizer, OptimizerConfig
from vrp_optimizer.adapter import LogisticsEnvironmentAdapter

logger = logging.getLogger(__name__)


def my_solver(env: LogisticsEnvironment) -> Dict:
    """
    Main solver function using article-based VRP optimizer.
    
    Args:
        env: LogisticsEnvironment instance
        
    Returns:
        Solution dict with routes in LogisticsEnvironment format
    """
    # Determine problem size for adaptive configuration
    num_orders = len(env.get_all_order_ids())

    # Configure optimizer with adaptive settings
    config = OptimizerConfig(
        # Load balancing - lower target to create more (smaller) clusters
        # This helps avoid oversized clusters that exceed vehicle capacity
        min_load_target=0.60,
        max_load_target=0.75,
        global_load_target=0.65,  # Reduced from 0.80 to 0.65

        # Clustering - use spatial_sweep for better handling of ring/spread geometries
        initial_cluster_method='spatial_sweep',  # Changed from 'kmeans'

        # Rebalancing
        rebalancing_enabled=True,
        rebalancing_max_iterations=10,

        # Route optimization - increased iterations for better local search
        route_construction_method='insertion',
        local_search_enabled=True,
        local_search_operators=['2opt', 'or_opt', 'swap'],
        local_search_max_iterations=250,  # Increased from 100 to 250

        # Parallelization - enable for large problems (60+ orders)
        parallel_enabled=(num_orders >= 60),

        # Caching
        cache_enabled=True,
        distance_cache_size=10000,

        # Objective - bias toward serving more orders
        objective='utilization',  # Changed from 'balanced'
        distance_weight=0.3,      # Reduced from 0.6
        time_weight=0.1,          # Reduced from 0.2
        utilization_weight=0.6,   # Increased from 0.2

        # Logging
        verbose=True,
        log_level='INFO',
    )

    # Further increase iterations for large instances
    if num_orders >= 60:
        config.local_search_max_iterations = 300
    
    # Create optimizer
    optimizer = VRPOptimizer(config)
    
    # Solve VRP
    solution = optimizer.solve(env)
    
    # Convert to LogisticsEnvironment format
    adapter = LogisticsEnvironmentAdapter(env)
    env_solution = adapter.convert_solution(solution)
    
    return env_solution


# Alias for backward compatibility
solver = my_solver


if __name__ == '__main__':
    # Test the solver
    env = LogisticsEnvironment()
    env.generate_new_scenario(seed=42)
    
    solution = my_solver(env)
    print(f"\nSolution generated with {len(solution['routes'])} routes")

