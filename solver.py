"""
Contestant solver for the Robin Logistics Environment.

Implements the article-based VRP optimizer using:
- Divide-and-conquer with intelligent clustering
- Capacity-aware, density-driven grouping
- Neighbor-aware rebalancing
- Parallel atomic route optimization
- Near-linear scaling on consumer hardware
"""
from typing import Dict

from robin_logistics import LogisticsEnvironment
from solvers.hot_bots_solver_article import my_solver as article_solver


def my_solver(env) -> Dict:
    """Main solver function
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps
    """
    # Use the article-based VRP optimizer
    return article_solver(env)


# Alias for backward compatibility with test files
solver = my_solver

if __name__ == '__main__':
    env = LogisticsEnvironment()
    solution = my_solver(env)
    print(f"\nSolution generated with {len(solution['routes'])} routes")
