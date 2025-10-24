from itertools import permutations
from typing import List, Dict

from solver import haversine_distance, calculate_route_distance


def nearest_neighbor_route(env, order_ids: List[str], start_node_id: int,
                           adjacency_list: Dict) -> List[str]:
    """Construct route using nearest neighbor heuristic.

    Optimized version that caches node coordinates.

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs
        start_node_id: Starting node (warehouse)
        adjacency_list: Road network

    Returns:
        Ordered list of order IDs
    """
    if not order_ids:
        return []

    route = []
    remaining = set(order_ids)
    current_node = start_node_id

    while remaining:
        nearest_order = None
        nearest_distance = float('inf')

        # Cache current node coordinates
        curr_node_obj = env.nodes[current_node]
        curr_lat, curr_lon = curr_node_obj.lat, curr_node_obj.lon

        for order_id in remaining:
            order_node = env.orders[order_id].destination.id
            order_node_obj = env.nodes[order_node]

            # Use haversine for speed
            distance = haversine_distance(curr_lat, curr_lon, order_node_obj.lat, order_node_obj.lon)

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_order = order_id

        route.append(nearest_order)
        remaining.remove(nearest_order)
        current_node = env.orders[nearest_order].destination.id

    return route


def optimal_route_small(env, order_ids: List[str], start_node_id: int) -> List[str]:
    """Find optimal route for small number of orders using brute force.

    Optimized version that pre-computes node coordinates and uses a distance cache.

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs (should be small, <= 7)
        start_node_id: Starting node

    Returns:
        Optimal ordered list of order IDs
    """
    if len(order_ids) <= 1:
        return order_ids

    if len(order_ids) > 10:  # Safety limit
        return nearest_neighbor_route(env, order_ids, start_node_id, {})

    # Pre-compute node coordinates for all orders
    order_coords = {}
    for order_id in order_ids:
        order_node = env.orders[order_id].destination.id
        order_obj = env.nodes[order_node]
        order_coords[order_id] = (order_node, order_obj.lat, order_obj.lon)

    depot_obj = env.nodes[start_node_id]
    depot_lat, depot_lon = depot_obj.lat, depot_obj.lon

    best_route = None
    best_distance = float('inf')

    for perm in permutations(order_ids):
        total_distance = 0
        current_node = start_node_id
        curr_lat, curr_lon = depot_lat, depot_lon

        for order_id in perm:
            order_node, order_lat, order_lon = order_coords[order_id]
            distance = haversine_distance(curr_lat, curr_lon, order_lat, order_lon)
            total_distance += distance
            current_node = order_node
            curr_lat, curr_lon = order_lat, order_lon

        # Return to depot
        total_distance += haversine_distance(curr_lat, curr_lon, depot_lat, depot_lon)

        if total_distance < best_distance:
            best_distance = total_distance
            best_route = list(perm)

    return best_route if best_route else order_ids


def two_opt_optimization(env, route: List[str], start_node_id: int) -> List[str]:
    """Apply 2-opt local search to improve route.

    Optimized version that caches the current best distance to avoid redundant calculations.

    Args:
        env: LogisticsEnvironment instance
        route: Current route (list of order IDs)
        start_node_id: Starting node

    Returns:
        Improved route
    """
    if len(route) < 3:
        return route

    improved = True
    best_route = route.copy()
    best_distance = calculate_route_distance(env, best_route, start_node_id)

    while improved:
        improved = False

        for i in range(len(best_route) - 1):
            for j in range(i + 2, len(best_route)):
                # Try reversing segment [i+1:j+1]
                new_route = best_route[:i + 1] + best_route[i + 1:j + 1][::-1] + best_route[j + 1:]

                # Calculate new distance
                new_distance = calculate_route_distance(env, new_route, start_node_id)

                if new_distance < best_distance:
                    best_route = new_route
                    best_distance = new_distance
                    improved = True
                    break

            if improved:
                break

    return best_route