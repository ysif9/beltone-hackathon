"""
Contestant solver for the Robin Logistics Environment.

Generates a valid solution using basic assignment and dijkstra-based routing.
Implements the proposed VRPTW algorithm using K-means, OPTICS, Nearest Neighbor, and 2-opt.
"""
from typing import Dict

from robin_logistics import LogisticsEnvironment
from solvers.hot_bots_solver_37 import my_solver as solver_35


def my_solver(env) -> Dict:
    """Main solver function
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps
    """
    # Use the fixed hot_bots_solver_35 implementation
    return solver_35(env)


# Alias for backward compatibility with test files
solver = my_solver

if __name__ == '__main__':
    env = LogisticsEnvironment()
    solution = my_solver(env)
    print(f"\nSolution generated with {len(solution['routes'])} routes")
