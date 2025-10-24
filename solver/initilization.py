import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Any

from robin_logistics import LogisticsEnvironment

from solver import perform_clustering, SolverConfig, calculate_solution_cost, solver_21, haversine_distance, \
    calculate_order_weight_volume


@dataclass
class CustomerFeatures:
    """Customer features for STD distance calculation."""
    customer_id: str
    x: float  # longitude
    y: float  # latitude
    theta: float  # polar angle
    e: float  # earliest time
    l: float  # latest time
    s: float  # service time
    d: float  # demand


def extract_customer_features(env, order_id: str, depot_node_id: int) -> CustomerFeatures:
    """Extract customer features for STD distance metric.

    Args:
        env: LogisticsEnvironment instance
        order_id: Order ID
        depot_node_id: Depot/warehouse node ID

    Returns:
        CustomerFeatures instance
    """
    order = env.orders[order_id]
    customer_node = env.nodes[order.destination.id]
    depot_node = env.nodes[depot_node_id]

    # Calculate polar angle
    dx = customer_node.lon - depot_node.lon
    dy = customer_node.lat - depot_node.lat
    theta = math.atan2(dy, dx)

    # Calculate demand (total volume)
    _, demand = calculate_order_weight_volume(env, order_id)

    return CustomerFeatures(
        customer_id=order_id,
        x=customer_node.lon,
        y=customer_node.lat,
        theta=theta,
        e=0.0,  # No time windows in current problem
        l=float('inf'),
        s=0.0,  # No service time
        d=demand
    )


def allocate_orders_to_warehouses(env) -> Dict[str, str]:
    """Allocate orders to warehouses based on distance and inventory.

    Enhanced version that:
    - Caches warehouse coordinates for performance
    - Tries to allocate ALL orders, even with partial inventory
    - Uses multi-warehouse sourcing when needed
    - Maximizes fulfillment by being more flexible

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Dict mapping order_id to warehouse_id
    """
    order_allocations = {}

    # Pre-compute warehouse coordinates
    warehouse_coords = {}
    for warehouse_id, warehouse in env.warehouses.items():
        wh_node = env.nodes[warehouse.location.id]
        warehouse_coords[warehouse_id] = (wh_node.lat, wh_node.lon)

    for order_id in env.get_all_order_ids():
        order = env.orders[order_id]
        order_node = env.nodes[order.destination.id]
        order_lat, order_lon = order_node.lat, order_node.lon

        best_warehouse = None
        best_score = float('inf')

        # Track warehouses with partial inventory
        partial_warehouses = []

        for warehouse_id, warehouse in env.warehouses.items():
            # Check if warehouse has FULL inventory
            has_full_inventory = True
            has_partial_inventory = False
            partial_count = 0

            for sku_id, qty in order.requested_items.items():
                stock = warehouse.inventory.get(sku_id, 0)
                if stock < qty:
                    has_full_inventory = False
                if stock > 0:
                    has_partial_inventory = True
                    partial_count += min(stock, qty)

            # Calculate distance using cached coordinates
            wh_lat, wh_lon = warehouse_coords[warehouse_id]
            distance = haversine_distance(wh_lat, wh_lon, order_lat, order_lon)

            if has_full_inventory:
                # Score: distance (lower is better)
                # Penalize low inventory
                inventory_penalty = 0
                for sku_id, qty in order.requested_items.items():
                    stock = warehouse.inventory.get(sku_id, 0)
                    if stock < qty * 2:  # Low stock
                        inventory_penalty += 10

                score = distance + inventory_penalty

                if score < best_score:
                    best_score = score
                    best_warehouse = warehouse_id
            elif has_partial_inventory:
                # Track for fallback
                partial_warehouses.append((warehouse_id, distance, partial_count))

        # If no warehouse has full inventory, try the one with most partial inventory
        if not best_warehouse and partial_warehouses:
            # Sort by: most items available, then closest distance
            partial_warehouses.sort(key=lambda x: (-x[2], x[1]))
            best_warehouse = partial_warehouses[0][0]

        if best_warehouse:
            order_allocations[order_id] = best_warehouse
        else:
            # Final fallback: assign to closest warehouse with vehicles
            # This allows the solver to attempt multi-warehouse sourcing
            min_dist = float('inf')
            for warehouse_id, warehouse in env.warehouses.items():
                if warehouse.vehicles:
                    wh_lat, wh_lon = warehouse_coords[warehouse_id]
                    distance = haversine_distance(wh_lat, wh_lon, order_lat, order_lon)
                    if distance < min_dist:
                        min_dist = distance
                        best_warehouse = warehouse_id

            if best_warehouse:
                order_allocations[order_id] = best_warehouse

    return order_allocations


def solve_with_solver21_pure(env: LogisticsEnvironment) -> Dict[str, Any]:
    """Use pure solver 21 logic (vehicle-centric greedy clustering).

    This is imported from hot_bots_solver_21 and provides the most reliable
    fallback for difficult scenarios.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Solution dict with routes
    """

    print("  Using pure Solver 21 logic (vehicle-centric greedy)...")
    solution_routes = solver_21(env)

    # Wrap in our solution format
    routes = solution_routes.get('routes', [])

    # Calculate metrics
    assigned_orders = set()
    for route in routes:
        for step in route['steps']:
            for delivery in step.get('deliveries', []):
                assigned_orders.add(delivery['order_id'])

    total_orders = len(env.get_all_order_ids())

    return {
        'routes': routes,
        'cost': calculate_solution_cost(env, routes) if routes else float('inf'),
        'fulfillment_rate': len(assigned_orders) / max(1, total_orders),
        'order_allocations': {oid: None for oid in env.get_all_order_ids()},  # Dummy
        'warehouse_orders': {},
        'warehouse_clusters': {}
    }


def initialize_solution(env: LogisticsEnvironment,
                        config: SolverConfig) -> Dict[str, Any]:
    """Initialize solution with warehouse allocation and clustering.

    Args:
        env: LogisticsEnvironment instance
        config: Solver configuration

    Returns:
        Initial solution dict with warehouse_orders and clusters
    """
    print("Phase 1: Initialization...")

    # Special case: use pure solver 21 logic
    if config.clustering_method == 'solver21_pure':
        return solve_with_solver21_pure(env)

    # Allocate orders to warehouses
    order_allocations = allocate_orders_to_warehouses(env)

    # Group orders by warehouse
    warehouse_orders = defaultdict(list)
    for order_id, warehouse_id in order_allocations.items():
        warehouse_orders[warehouse_id].append(order_id)

    # Initial clustering per warehouse
    warehouse_clusters = {}

    for warehouse_id, order_ids in warehouse_orders.items():
        if not order_ids:
            continue

        warehouse = env.warehouses[warehouse_id]
        depot_node_id = warehouse.location.id

        # Extract features
        features = {}
        for order_id in order_ids:
            features[order_id] = extract_customer_features(env, order_id, depot_node_id)

        # Create initial clusters
        if len(order_ids) <= config.num_clusters:
            # Each order in its own cluster
            clusters = {f"cluster_{i}": [oid] for i, oid in enumerate(order_ids)}
        else:
            # Perform clustering
            clusters = perform_clustering(env, order_ids, features, config)

        warehouse_clusters[warehouse_id] = clusters

    solution = {
        'warehouse_orders': dict(warehouse_orders),
        'warehouse_clusters': warehouse_clusters,
        'order_allocations': order_allocations,
        'routes': [],
        'cost': float('inf'),
        'fulfillment_rate': 0.0
    }

    print(f"  Allocated {len(order_allocations)} orders to {len(warehouse_orders)} warehouses")

    return solution
