import time
from typing import Dict, Any

from robin_logistics import LogisticsEnvironment

from solver import evaluate_solution, compare_solutions, get_fallback_configs, get_solver_config, \
    calculate_solution_cost, construct_route_steps, two_opt_optimization, perturb_solution, improve_solution, \
    select_solution, initialize_solution, SolverConfig


def should_stop(iteration: int, best_solution: Dict[str, Any],
                no_improvement_count: int, start_time: float,
                config: SolverConfig) -> bool:
    """Check if solver should stop.

    Args:
        iteration: Current iteration number
        best_solution: Best solution found so far
        no_improvement_count: Number of iterations without improvement
        start_time: Start time of solver
        config: Solver configuration

    Returns:
        True if should stop
    """
    # Max iterations
    if iteration >= config.max_iterations:
        print(f"  Stopping: Max iterations ({config.max_iterations}) reached")
        return True

    # Time limit
    elapsed = time.time() - start_time
    if elapsed >= config.time_limit_seconds:
        print(f"  Stopping: Time limit ({config.time_limit_seconds}s) reached")
        return True

    # No improvement
    if no_improvement_count >= config.no_improvement_limit:
        print(f"  Stopping: No improvement for {config.no_improvement_limit} iterations")
        return True

    # Perfect solution
    if best_solution['fulfillment_rate'] >= 1.0 and best_solution['cost'] < float('inf'):
        print(f"  Stopping: Perfect solution found (100% fulfillment)")
        return True

    return False


def solve_with_config(env: LogisticsEnvironment, config: SolverConfig,
                      strategy_name: str = "default") -> Dict[str, Any]:
    """Solve with a specific configuration.

    Args:
        env: LogisticsEnvironment instance
        config: Solver configuration
        strategy_name: Name of the strategy for logging

    Returns:
        Solution dict with routes and metadata
    """
    print(f"\n{'=' * 70}")
    print(f"STRATEGY: {strategy_name}")
    print(f"{'=' * 70}")
    print(f"  Clustering: {config.clustering_method}")
    print(f"  Route construction: {config.route_construction}")
    print(f"  Max iterations: {config.max_iterations}")

    start_time = time.time()

    # Phase 1: Initialize
    solution = initialize_solution(env, config)

    # Special case: solver21_pure returns complete solution, skip improvement loop
    if config.clustering_method == 'solver21_pure':
        elapsed = time.time() - start_time
        print(f"\n  Strategy complete in {elapsed:.2f}s")
        print(f"  Cost: {solution['cost']:.2f}")
        print(f"  Fulfillment: {solution['fulfillment_rate']:.1%}")
        print(f"  Routes: {len(solution['routes'])}")

        return {
            'is_valid': True,  # Assume valid, will be checked later
            'validation_message': '',
            'cost': solution['cost'],
            'fulfillment_rate': solution['fulfillment_rate'],
            'orders_fulfilled': int(solution['fulfillment_rate'] * len(env.get_all_order_ids())),
            'total_orders': len(env.get_all_order_ids()),
            'num_routes': len(solution['routes']),
            'routes': solution['routes']
        }

    # Phase 3: Improve initial solution (skip perturbation for first iteration)
    solution = improve_solution(solution, env, config)

    best_solution = solution.copy()
    no_improvement_count = 0

    # Iterative improvement loop
    for iteration in range(1, config.max_iterations):
        # Phase 2: Perturb (pass iteration for randomization)
        candidate = perturb_solution(solution, env, config, iteration)

        # Phase 3: Improve
        candidate = improve_solution(candidate, env, config)

        # Phase 4: Select between current solution and candidate
        solution = select_solution(solution, candidate, config)

        # Update best solution
        improved = False

        def is_better(sol1, sol2):
            """Check if sol1 is better than sol2 (prioritize fulfillment, then cost)."""
            if sol1['fulfillment_rate'] > sol2['fulfillment_rate']:
                return True
            elif sol1['fulfillment_rate'] == sol2['fulfillment_rate']:
                return sol1['cost'] < sol2['cost']
            return False

        # Check if candidate is better than best
        if is_better(candidate, best_solution):
            best_solution = candidate.copy()
            improved = True
        # Check if current solution is better than best
        elif is_better(solution, best_solution):
            best_solution = solution.copy()
            improved = True

        if improved:
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Check stopping criteria
        if should_stop(iteration, best_solution, no_improvement_count,
                       start_time, config):
            break

    elapsed = time.time() - start_time

    print(f"\n  Strategy complete in {elapsed:.2f}s")
    print(f"  Cost: {best_solution['cost']:.2f}")
    print(f"  Fulfillment: {best_solution['fulfillment_rate']:.1%}")
    print(f"  Routes: {len(best_solution['routes'])}")

    return {
        'routes': best_solution['routes'],
        'cost': best_solution['cost'],
        'fulfillment_rate': best_solution['fulfillment_rate'],
        'strategy_name': strategy_name,
        'elapsed_time': elapsed
    }


def post_optimize_cost(env: LogisticsEnvironment, solution: Dict[str, Any]) -> Dict[str, Any]:
    """Post-optimization to reduce cost while maintaining 100% fulfillment.

    Applies aggressive 2-opt to all routes to minimize total distance.

    Args:
        env: LogisticsEnvironment instance
        solution: Current solution with 100% fulfillment

    Returns:
        Optimized solution
    """
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    optimized_routes = []

    for route in solution['routes']:
        # Extract order IDs from route
        order_ids = []
        for step in route['steps']:
            for delivery in step['deliveries']:
                if delivery['order_id'] not in order_ids:
                    order_ids.append(delivery['order_id'])

        if len(order_ids) < 2:
            # Can't optimize single-order routes
            optimized_routes.append(route)
            continue

        # Get warehouse and vehicle info
        vehicle_id = route['vehicle_id']
        vehicle = env.get_vehicle_by_id(vehicle_id)

        # Find warehouse ID by checking which warehouse has this vehicle
        warehouse_id = None
        warehouse_node = None
        for wh_id, wh in env.warehouses.items():
            if any(v.id == vehicle_id for v in wh.vehicles):
                warehouse_id = wh_id
                warehouse_node = wh.location.id
                break

        if not warehouse_id:
            # Can't find warehouse, keep original route
            optimized_routes.append(route)
            continue

        # Apply 2-opt optimization to order sequence
        optimized_order_ids = two_opt_optimization(env, order_ids, warehouse_node)

        # Reconstruct route with optimized sequence
        optimized_route = construct_route_steps(env, vehicle_id, optimized_order_ids,
                                                warehouse_id, adjacency_list)

        if optimized_route:
            optimized_routes.append(optimized_route)
        else:
            # If optimization failed, keep original
            optimized_routes.append(route)

    # Return optimized solution
    return {
        'routes': optimized_routes,
        'cost': calculate_solution_cost(env, optimized_routes),
        'fulfillment_rate': solution['fulfillment_rate']
    }


def my_solver(env: LogisticsEnvironment) -> Dict:
    """Main solver implementing the unified modular metaheuristic framework.

    This solver combines the best approaches from all existing solvers:
    - STD distance metrics and clustering from DRI solvers (10, 11)
    - Binary Tree K-Means with volume constraints from solvers (5, 7, 18)
    - 2-opt local search from hybrid solvers (26, 27)
    - **INTEGRATED: hot_bots_solver_21 core algorithms** (PRIMARY)
      * Inventory-aware sourcing with low-stock penalties
      * Greedy proximity-based clustering
      * First-visit-only route construction (prevents loop errors)
      * Hybrid optimal/NN routing
    - **Multi-strategy fallback mechanism** for robustness
    - Adaptive configuration based on problem size

    Framework phases:
    1. INITIALIZATION: Warehouse allocation, feature extraction, clustering
    2. PERTURBATION: Cluster refinement, volume-constrained splitting
    3. IMPROVEMENT: Route construction, local search, vehicle packing
    4. SELECTION: Solution evaluation, acceptance criteria
    5. STOPPING: Max iterations, time limit, no improvement counter
    6. FALLBACK: Try alternative strategies if primary fails or underperforms

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Solution dict with routes
    """
    # Clear caches for fresh run
    global _order_weight_volume_cache
    _order_weight_volume_cache.clear()

    print("=" * 70)
    print("UNIFIED MODULAR VRP SOLVER (with Multi-Strategy Fallback)")
    print("=" * 70)

    overall_start_time = time.time()

    # Get adaptive configuration
    base_config = get_solver_config(env)

    print(f"\nBase Configuration:")
    print(f"  Clustering: {base_config.clustering_method}")
    print(f"  Route construction: {base_config.route_construction}")
    print(f"  Multi-strategy fallback: {base_config.use_multi_strategy_fallback}")
    if base_config.use_multi_strategy_fallback:
        print(f"  Fallback trigger: Any solution with <100% fulfillment or invalid")

    # Try primary strategy
    primary_solution = solve_with_config(env, base_config, "Primary (Solver 21 Greedy)")
    primary_eval = evaluate_solution(env, primary_solution)

    best_solution = primary_eval
    best_strategy = "Primary (Solver 21 Greedy)"

    # Check if we need fallback strategies
    need_fallback = False
    if base_config.use_multi_strategy_fallback:
        if not primary_eval['is_valid']:
            print(f"\n⚠️  Primary strategy produced INVALID solution!")
            print(f"   Validation: {primary_eval['validation_message']}")
            need_fallback = True
        elif primary_eval['fulfillment_rate'] < 1.0:
            # Trigger fallback for any non-perfect solution to try to achieve 100%
            print(f"\n⚠️  Primary strategy fulfillment ({primary_eval['fulfillment_rate']:.1%}) "
                  f"is not perfect (100%)")
            print(f"   Attempting fallback strategies to find better solution...")
            need_fallback = True

    # Try fallback strategies if needed
    if need_fallback:
        print(f"\n{'=' * 70}")
        print("ACTIVATING FALLBACK STRATEGIES")
        print(f"{'=' * 70}")

        fallback_configs = get_fallback_configs(env, base_config)
        strategy_names = [
            "Fallback 1 (Solver21 Pure)",
            "Fallback 2 (K-means + Solver21)",
            "Fallback 3 (Binary Tree + Solver21)",
            "Fallback 4 (OPTICS + Hybrid)",
            "Fallback 5 (K-means + Optimal)"
        ]

        for i, (config, name) in enumerate(zip(fallback_configs, strategy_names)):
            try:
                fallback_solution = solve_with_config(env, config, name)
                fallback_eval = evaluate_solution(env, fallback_solution)

                # Compare with best so far
                if compare_solutions(fallback_eval, best_solution) == fallback_eval:
                    best_solution = fallback_eval
                    best_strategy = name
                    print(f"\n✓ New best solution from {name}!")

                    # If we found a perfect solution, stop trying
                    if fallback_eval['is_valid'] and fallback_eval['fulfillment_rate'] >= 1.0:
                        print(f"  Perfect solution found, stopping fallback search.")
                        break
            except Exception as e:
                print(f"\n✗ Strategy {name} failed with error: {e}")
                continue

    # POST-OPTIMIZATION: If we have 100% fulfillment, try to reduce cost
    if best_solution['is_valid'] and best_solution['fulfillment_rate'] >= 1.0:
        print()
        print("=" * 70)
        print("POST-OPTIMIZATION: 100% Fulfillment Achieved")
        print("=" * 70)
        print("Attempting cost reduction while maintaining fulfillment...")

        # Try to consolidate routes or apply more aggressive 2-opt
        optimized_solution = post_optimize_cost(env, best_solution)
        optimized_eval = evaluate_solution(env, optimized_solution)

        # Only accept if it maintains 100% fulfillment and reduces cost
        if (optimized_eval['is_valid'] and
            optimized_eval['fulfillment_rate'] >= 1.0 and
            optimized_eval['cost'] < best_solution['cost']):
            cost_savings = best_solution['cost'] - optimized_eval['cost']
            print(f"✓ Cost reduced by {cost_savings:.2f} ({cost_savings/best_solution['cost']*100:.1f}%)")
            best_solution = optimized_eval
        else:
            print("  No cost improvement found while maintaining 100% fulfillment")

    # Print final summary
    elapsed = time.time() - overall_start_time

    print()
    print("=" * 70)
    print("SOLVER COMPLETE")
    print("=" * 70)
    print(f"Best strategy: {best_strategy}")
    print(f"Total time: {elapsed:.2f}s")
    print(f"Solution valid: {best_solution['is_valid']}")
    if best_solution['is_valid']:
        print(f"Cost: {best_solution['cost']:.2f}")
        print(f"Fulfillment: {best_solution['fulfillment_rate']:.1%}")
        print(f"Orders fulfilled: {best_solution['orders_fulfilled']}/{best_solution['total_orders']}")

        # Calculate estimated scenario score (assuming benchmark cost ~= our cost)
        # This is just an estimate for debugging
        if best_solution['fulfillment_rate'] < 1.0:
            penalty = best_solution['cost'] * (100 - best_solution['fulfillment_rate'] * 100)
            estimated_score = best_solution['cost'] + penalty
            print(f"Estimated penalty: {penalty:.2f}")
            print(f"Estimated scenario score: {estimated_score:.2f}")
    else:
        print(f"Validation message: {best_solution['validation_message']}")
    print(f"Routes: {best_solution['num_routes']}")
    print("=" * 70)

    return {"routes": best_solution['routes']}
