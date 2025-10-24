from collections import defaultdict
from typing import List, Dict, Any

from robin_logistics import LogisticsEnvironment

from solver import construct_route_steps, nearest_neighbor_route, calculate_order_weight_volume, SolverConfig, \
    haversine_distance, calculate_solution_cost, two_opt_optimization, optimal_route_small, \
    construct_route_steps_solver21


def improve_solution(solution: Dict[str, Any], env: LogisticsEnvironment,
                     config: SolverConfig) -> Dict[str, Any]:
    """Improve solution by constructing and optimizing routes.

    Args:
        solution: Current solution
        env: LogisticsEnvironment instance
        config: Solver configuration

    Returns:
        Improved solution with routes
    """
    print("Phase 3: Improvement...")

    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    all_routes = []
    assigned_orders = set()
    used_vehicles = set()  # Track used vehicles globally

    for warehouse_id, clusters in solution['warehouse_clusters'].items():
        warehouse = env.warehouses[warehouse_id]
        warehouse_node = warehouse.location.id

        # Get available vehicles sorted by capacity (excluding already used ones)
        available_vehicles = [v for v in warehouse.vehicles if v.id not in used_vehicles]
        available_vehicles = sorted(available_vehicles,
                                    key=lambda v: v.capacity_weight, reverse=True)

        vehicle_idx = 0

        # Sort clusters by size (largest first)
        sorted_clusters = sorted(clusters.items(),
                                 key=lambda x: len(x[1]), reverse=True)

        for cluster_id, order_ids in sorted_clusters:
            if not order_ids:
                continue

            # Try to assign orders from this cluster
            remaining = order_ids.copy()

            while remaining and vehicle_idx < len(available_vehicles):
                vehicle = available_vehicles[vehicle_idx]

                # Try to fit as many orders as possible - OPTIMIZED PACKING
                batch = []
                batch_weight = 0.0
                batch_volume = 0.0

                # Cache vehicle capacities
                vehicle_cap_weight = vehicle.capacity_weight
                vehicle_cap_volume = vehicle.capacity_volume

                # Sort remaining orders by size (smallest first) for better bin packing
                remaining_with_size = []
                for order_id in remaining:
                    w, v = calculate_order_weight_volume(env, order_id)
                    remaining_with_size.append((order_id, w, v))

                # Try smallest orders first to maximize count
                remaining_with_size.sort(key=lambda x: (x[1] + x[2]))

                for order_id, w, v in remaining_with_size:
                    # Use <= to maximize capacity utilization
                    # Add small epsilon for floating point tolerance
                    if (batch_weight + w <= vehicle_cap_weight * 1.001 and
                            batch_volume + v <= vehicle_cap_volume * 1.001):
                        batch.append(order_id)
                        batch_weight += w
                        batch_volume += v

                if not batch:
                    vehicle_idx += 1
                    continue

                # Construct route for this batch
                if config.route_construction == 'solver21':
                    # Use solver 21's hybrid approach with first-visit-only construction
                    # Hybrid: optimal for small, NN for large
                    if len(batch) <= config.max_route_size_for_optimal:
                        ordered_batch = optimal_route_small(env, batch, warehouse_node)
                    else:
                        ordered_batch = nearest_neighbor_route(env, batch, warehouse_node,
                                                               adjacency_list)

                    # Use solver 21's robust route construction
                    route = construct_route_steps_solver21(env, vehicle.id, ordered_batch,
                                                           warehouse_id, adjacency_list)
                elif config.route_construction == 'optimal' and \
                        len(batch) <= config.max_route_size_for_optimal:
                    ordered_batch = optimal_route_small(env, batch, warehouse_node)
                    # Apply local search
                    if config.local_search_method in ['2-opt', 'all']:
                        ordered_batch = two_opt_optimization(env, ordered_batch, warehouse_node)
                    route = construct_route_steps(env, vehicle.id, ordered_batch,
                                                  warehouse_id, adjacency_list)
                elif config.route_construction == 'hybrid' and \
                        len(batch) <= config.max_route_size_for_optimal:
                    ordered_batch = optimal_route_small(env, batch, warehouse_node)
                    # Apply local search
                    if config.local_search_method in ['2-opt', 'all']:
                        ordered_batch = two_opt_optimization(env, ordered_batch, warehouse_node)
                    route = construct_route_steps(env, vehicle.id, ordered_batch,
                                                  warehouse_id, adjacency_list)
                else:
                    ordered_batch = nearest_neighbor_route(env, batch, warehouse_node,
                                                           adjacency_list)
                    # Apply local search
                    if config.local_search_method in ['2-opt', 'all']:
                        ordered_batch = two_opt_optimization(env, ordered_batch, warehouse_node)
                    route = construct_route_steps(env, vehicle.id, ordered_batch,
                                                  warehouse_id, adjacency_list)

                if route:
                    all_routes.append(route)
                    assigned_orders.update(batch)
                    used_vehicles.add(vehicle.id)  # Mark vehicle as used
                    for order_id in batch:
                        remaining.remove(order_id)
                    vehicle_idx += 1
                else:
                    vehicle_idx += 1

    # Rescue phase for unassigned orders - ENHANCED with multi-trip support
    if config.rescue_phase_enabled:
        all_order_ids = set(solution['order_allocations'].keys())
        unassigned = all_order_ids - assigned_orders

        if unassigned:
            print(f"  Rescue phase: {len(unassigned)} unassigned orders")
            # Enable multi-trip to maximize fulfillment
            rescue_routes = rescue_phase(env, list(unassigned), adjacency_list, config,
                                        used_vehicles, enable_multi_trip=True)
            all_routes.extend(rescue_routes)
            for route in rescue_routes:
                for step in route['steps']:
                    for delivery in step['deliveries']:
                        assigned_orders.add(delivery['order_id'])

            # If still have unassigned, try single-order routes for critical fulfillment
            remaining_unassigned = all_order_ids - assigned_orders
            if remaining_unassigned:
                print(f"  Final rescue attempt: {len(remaining_unassigned)} still unassigned")
                final_rescue = rescue_single_orders(env, list(remaining_unassigned),
                                                    adjacency_list, config, used_vehicles)
                all_routes.extend(final_rescue)
                for route in final_rescue:
                    for step in route['steps']:
                        for delivery in step['deliveries']:
                            assigned_orders.add(delivery['order_id'])
                    # Mark vehicle as used
                    used_vehicles.add(route['vehicle_id'])

    # Update solution
    improved = solution.copy()
    improved['routes'] = all_routes
    improved['cost'] = calculate_solution_cost(env, all_routes)
    improved['fulfillment_rate'] = len(assigned_orders) / max(1, len(solution['order_allocations']))

    print(f"  Generated {len(all_routes)} routes, fulfillment: {improved['fulfillment_rate']:.1%}")

    return improved


# ============================================================================
# SECTION 11: RESCUE OPERATIONS
# ============================================================================
# Aggressive rescue operations for maximum fulfillment:
# - rescue_single_orders(): Creates dedicated single-order routes
# - rescue_phase(): Multi-trip rescue with up to 5 passes per vehicle
# These prioritize fulfillment over cost to minimize the penalty term.
# ============================================================================

def rescue_single_orders(env, unassigned_orders: List[str], adjacency_list: Dict,
                        config: SolverConfig, used_vehicles: set) -> List[Dict]:
    """Final rescue attempt: create single-order routes for critical fulfillment.

    This function tries to fulfill remaining orders by creating dedicated routes,
    even if it's not cost-optimal. Prioritizes fulfillment over cost.

    Args:
        env: LogisticsEnvironment instance
        unassigned_orders: List of unassigned order IDs
        adjacency_list: Road network
        config: Solver configuration
        used_vehicles: Set of already used vehicle IDs

    Returns:
        List of single-order rescue routes
    """
    rescue_routes = []

    for order_id in unassigned_orders:
        order = env.orders[order_id]
        w, v = calculate_order_weight_volume(env, order_id)

        # Find any UNUSED vehicle that can handle this order
        best_vehicle = None
        best_warehouse = None
        min_distance = float('inf')

        for warehouse_id, warehouse in env.warehouses.items():
            # Check if warehouse has inventory (or can source it)
            has_inventory = all(
                warehouse.inventory.get(sku_id, 0) >= qty
                for sku_id, qty in order.requested_items.items()
            )

            # Find an UNUSED vehicle that can handle this order
            for vehicle in warehouse.vehicles:
                # Skip if vehicle already used
                if vehicle.id in used_vehicles:
                    continue

                if vehicle.capacity_weight >= w and vehicle.capacity_volume >= v:
                    # Calculate distance
                    wh_node = env.nodes[warehouse.location.id]
                    order_node = env.nodes[order.destination.id]
                    distance = haversine_distance(wh_node.lat, wh_node.lon,
                                                 order_node.lat, order_node.lon)

                    # Prefer warehouses with inventory, but accept any if desperate
                    score = distance if has_inventory else distance + 1000

                    if score < min_distance:
                        min_distance = score
                        best_vehicle = vehicle
                        best_warehouse = warehouse_id

        if best_vehicle and best_warehouse:
            # Create single-order route
            warehouse = env.warehouses[best_warehouse]
            warehouse_node = warehouse.location.id

            route = construct_route_steps(env, best_vehicle.id, [order_id],
                                         best_warehouse, adjacency_list)
            if route:
                rescue_routes.append(route)
                used_vehicles.add(best_vehicle.id)  # Mark as used

    if rescue_routes:
        print(f"  Single-order rescue: created {len(rescue_routes)} dedicated routes")

    return rescue_routes


def rescue_phase(env, unassigned_orders: List[str], adjacency_list: Dict,
                 config: SolverConfig, used_vehicles: set, enable_multi_trip: bool = True) -> List[Dict]:
    """Rescue phase to assign leftover orders using best insertion.

    Enhanced version with multi-trip support to maximize fulfillment.

    Args:
        env: LogisticsEnvironment instance
        unassigned_orders: List of unassigned order IDs
        adjacency_list: Road network
        config: Solver configuration
        used_vehicles: Set of already used vehicle IDs (for single-trip tracking)
        enable_multi_trip: If True, allows vehicles to make multiple trips

    Returns:
        List of rescue routes
    """
    rescue_routes = []
    remaining = unassigned_orders.copy()

    # Track vehicle usage per trip for multi-trip support
    vehicle_trip_count = defaultdict(int)

    # Try each warehouse - multiple passes for multi-trip
    max_passes = 5 if enable_multi_trip else 1

    for pass_num in range(max_passes):
        if not remaining:
            break

        for warehouse_id, warehouse in env.warehouses.items():
            if not remaining:
                break

            warehouse_node = warehouse.location.id

            # For multi-trip: use all vehicles, for single-trip: only unused ones
            if enable_multi_trip:
                available_vehicles = warehouse.vehicles
            else:
                available_vehicles = [v for v in warehouse.vehicles if v.id not in used_vehicles]

            for vehicle in available_vehicles:
                if not remaining:
                    break

                # Try to fit orders
                batch = []
                batch_weight = 0.0
                batch_volume = 0.0

                # Cache vehicle capacities
                vehicle_cap_weight = vehicle.capacity_weight
                vehicle_cap_volume = vehicle.capacity_volume

                for order_id in remaining[:]:
                    # Check inventory
                    order = env.orders[order_id]
                    has_inventory = all(
                        warehouse.inventory.get(sku_id, 0) >= qty
                        for sku_id, qty in order.requested_items.items()
                    )

                    if not has_inventory:
                        continue

                    w, v = calculate_order_weight_volume(env, order_id)
                    # Use <= to maximize capacity utilization
                    # Add small epsilon for floating point tolerance
                    if (batch_weight + w <= vehicle_cap_weight * 1.001 and
                            batch_volume + v <= vehicle_cap_volume * 1.001):
                        batch.append(order_id)
                        batch_weight += w
                        batch_volume += v

                if batch:
                    # Construct route
                    ordered_batch = nearest_neighbor_route(env, batch, warehouse_node,
                                                           adjacency_list)
                    route = construct_route_steps(env, vehicle.id, ordered_batch,
                                                  warehouse_id, adjacency_list)

                    if route:
                        rescue_routes.append(route)
                        vehicle_trip_count[vehicle.id] += 1
                        used_vehicles.add(vehicle.id)  # Mark vehicle as used
                        for order_id in batch:
                            if order_id in remaining:
                                remaining.remove(order_id)

    if enable_multi_trip and rescue_routes:
        print(f"  Multi-trip rescue: {len(rescue_routes)} routes created, "
              f"{len([v for v in vehicle_trip_count.values() if v > 1])} vehicles made multiple trips")

    return rescue_routes
