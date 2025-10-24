from dataclasses import dataclass

from robin_logistics import LogisticsEnvironment


@dataclass
class SolverConfig:
    """Configuration for the unified modular solver."""

    # Initialization
    clustering_method: str = 'greedy'  # k-means, optics, binary-tree, greedy (from solver 21)
    num_clusters: int = 5
    use_std_distance: bool = True  # Use STD distance metric

    # Perturbation
    volume_constraint: float = 2.8  # m³ for binary tree clustering
    use_binary_tree: bool = True
    perturbation_strength: float = 0.3  # 0-1, how much to perturb

    # Improvement
    local_search_method: str = '2-opt'  # 2-opt, swap, relocate, all
    route_construction: str = 'hybrid'  # nn, optimal, hybrid, solver21
    max_route_size_for_optimal: int = 7  # Max orders for brute force

    # Selection
    acceptance_criteria: str = 'greedy'  # greedy, threshold, simulated-annealing
    threshold_value: float = 0.05  # For threshold acceptance

    # Stopping
    max_iterations: int = 50
    time_limit_seconds: float = 30.0
    no_improvement_limit: int = 10

    # Vehicle assignment
    use_ffd_packing: bool = True  # First-Fit Decreasing
    rescue_phase_enabled: bool = True  # Two-phase solving

    # Solver 21 integration (inventory-aware sourcing)
    use_inventory_aware_sourcing: bool = True  # Use solver 21's smart sourcing
    inventory_penalty_weight: float = 1.0  # Weight for inventory penalty in sourcing
    use_first_visit_only: bool = True  # Only assign actions on first visit to node

    # Multi-strategy fallback
    use_multi_strategy_fallback: bool = True  # Try multiple strategies and pick best
    fallback_fulfillment_threshold: float = 0.80  # Legacy parameter (now triggers on <100%)
    max_fallback_strategies: int = 4  # Max number of strategies to try

    def __post_init__(self):
        """Adjust configuration based on problem characteristics."""
        pass


def get_solver_config(env: LogisticsEnvironment) -> SolverConfig:
    """Create solver configuration based on problem characteristics.

    ADAPTIVE STRATEGY: Prioritizes fulfillment to minimize penalty term in score formula:
    Score = Cost + Benchmark_Cost × (100 - Fulfillment%)

    The penalty for unfulfilled orders is typically much larger than route cost savings,
    so we aggressively optimize for 100% fulfillment first, then minimize cost.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        SolverConfig instance tuned for the problem
    """
    config = SolverConfig()

    # Adjust based on problem size
    order_count = len(env.get_all_order_ids())
    total_vehicles = sum(len(wh.vehicles) for wh in env.warehouses.values())

    # Calculate vehicle-to-order ratio to assess capacity constraints
    vehicle_order_ratio = total_vehicles / max(1, order_count)

    # ADAPTIVE STRATEGY: Choose approach based on scenario characteristics
    # High vehicle-to-order ratio: More flexibility, can optimize for cost
    # Low vehicle-to-order ratio: Tight capacity, must prioritize fulfillment

    if vehicle_order_ratio < 0.5:
        # TIGHT CAPACITY: Prioritize fulfillment aggressively
        print(f"  Adaptive strategy: TIGHT CAPACITY (ratio={vehicle_order_ratio:.2f})")
        print(f"  → Prioritizing fulfillment with aggressive multi-trip and rescue")
        config.clustering_method = 'greedy'  # Better for tight packing
        config.route_construction = 'solver21'  # Robust route construction
        config.rescue_phase_enabled = True  # Critical for fulfillment
        config.max_iterations = 3  # Quick iterations
        config.no_improvement_limit = 2
    elif order_count < 80:
        # SMALL-MEDIUM PROBLEM: Balance fulfillment and cost
        print(f"  Adaptive strategy: BALANCED (orders={order_count}, ratio={vehicle_order_ratio:.2f})")
        print(f"  → Balancing fulfillment and cost optimization")
        config.clustering_method = 'greedy'
        config.max_iterations = 5
        config.route_construction = 'solver21'
        config.no_improvement_limit = 2
    else:
        # LARGE PROBLEM: Use scalable methods, still prioritize fulfillment
        print(f"  Adaptive strategy: LARGE SCALE (orders={order_count})")
        print(f"  → Using scalable methods with fulfillment priority")
        config.clustering_method = 'optics'
        config.num_clusters = max(5, min(total_vehicles // 2, order_count // 8))
        config.max_iterations = 100
        config.time_limit_seconds = 60.0
        config.route_construction = 'hybrid'

    # Adjust local search based on problem size
    if order_count > 80:
        config.local_search_method = '2-opt'  # Faster for large problems
    else:
        config.local_search_method = 'all'  # Use all operators for small problems

    return config


def get_fallback_configs(env: LogisticsEnvironment, base_config: SolverConfig) -> List[SolverConfig]:
    """Generate alternative solver configurations for fallback strategies.

    Args:
        env: LogisticsEnvironment instance
        base_config: Base configuration

    Returns:
        List of alternative configurations to try
    """
    order_count = len(env.get_all_order_ids())
    total_vehicles = sum(len(wh.vehicles) for wh in env.warehouses.values())

    fallback_configs = []

    # Strategy 0: Use pure solver 21 logic (vehicle-centric greedy)
    # This is the most reliable fallback for problematic cases
    config0 = SolverConfig()
    config0.clustering_method = 'solver21_pure'  # Special flag to use solver 21 directly
    config0.route_construction = 'solver21'
    config0.max_iterations = 1  # Solver 21 doesn't iterate
    config0.no_improvement_limit = 1
    fallback_configs.append(config0)

    # Strategy 1: K-means clustering with solver21 route construction
    config1 = SolverConfig()
    config1.clustering_method = 'k-means'
    config1.num_clusters = max(3, min(total_vehicles // 2, order_count // 6))
    config1.route_construction = 'solver21'
    config1.max_iterations = 5
    config1.no_improvement_limit = 2
    config1.local_search_method = 'all' if order_count < 80 else '2-opt'
    fallback_configs.append(config1)

    # Strategy 2: Binary tree clustering with volume constraints
    config2 = SolverConfig()
    config2.clustering_method = 'binary-tree'
    config2.use_binary_tree = True
    config2.volume_constraint = 2.8
    config2.route_construction = 'solver21'
    config2.max_iterations = 5
    config2.no_improvement_limit = 2
    config2.local_search_method = 'all' if order_count < 80 else '2-opt'
    fallback_configs.append(config2)

    # Strategy 3: OPTICS clustering (density-based)
    config3 = SolverConfig()
    config3.clustering_method = 'optics'
    config3.route_construction = 'hybrid'
    config3.max_iterations = 10
    config3.no_improvement_limit = 3
    config3.local_search_method = '2-opt'
    fallback_configs.append(config3)

    # Strategy 4: Hybrid approach with optimal routing for small clusters
    config4 = SolverConfig()
    config4.clustering_method = 'k-means'
    config4.num_clusters = max(2, total_vehicles // 3)
    config4.route_construction = 'optimal'
    config4.max_route_size_for_optimal = 10  # More aggressive optimal routing
    config4.max_iterations = 5
    config4.no_improvement_limit = 2
    config4.local_search_method = 'all'
    fallback_configs.append(config4)

    return fallback_configs[:base_config.max_fallback_strategies + 1]  # +1 for solver21_pure

