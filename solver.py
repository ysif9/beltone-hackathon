#!/usr/bin/env python3

#pip install robin-logistics-env  --- Before first run install in the terminal
"""
Contestant solver for the Robin Logistics Environment.

Generates a valid solution using basic assignment and BFS-based routing.
"""
from robin_logistics import LogisticsEnvironment
from typing import Dict, List, Optional, Tuple, Set
from collections import deque, defaultdict
import math


def solver(env) -> Dict:
    """Generate a simple, valid solution using the road network.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps.
    """
    solution = {"routes": []}

    order_ids: List[str] = env.get_all_order_ids()
    available_vehicle_ids: List[str] = env.get_available_vehicles()
    #road_network = env.get_road_network_data()
    #adjacency_list = road_network.get("adjacency_list", {})
    warehouses = env.warehouses
    print(warehouses)

    return solution


# ============================================================================
# Helper Functions
# ============================================================================

def bfs_shortest_path(adjacency_list: Dict, start_node: int, end_node: int) -> Optional[List[int]]:
    """Find shortest path between two nodes using BFS.

    Args:
        adjacency_list: Graph adjacency list
        start_node: Starting node ID
        end_node: Target node ID

    Returns:
        List of node IDs representing the path, or None if no path exists
    """
    if start_node == end_node:
        return [start_node]

    if start_node not in adjacency_list:
        return None

    queue = deque([(start_node, [start_node])])
    visited = {start_node}

    while queue:
        current_node, path = queue.popleft()

        for neighbor in adjacency_list.get(current_node, []):
            if neighbor == end_node:
                return path + [neighbor]

            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    return None


def calculate_order_weight_volume(env, order_id: str) -> Tuple[float, float]:
    """Calculate total weight and volume for an order.

    Args:
        env: LogisticsEnvironment instance
        order_id: Order ID

    Returns:
        Tuple of (total_weight, total_volume)
    """
    order = env.orders[order_id]
    total_weight = 0.0
    total_volume = 0.0

    for sku_id, quantity in order.requested_items.items():
        sku = env.skus[sku_id]
        total_weight += sku.weight * quantity
        total_volume += sku.volume * quantity

    return total_weight, total_volume


def can_vehicle_handle_order(env, vehicle_id: str, order_id: str) -> bool:
    """Check if a vehicle can handle an order based on capacity.

    Args:
        env: LogisticsEnvironment instance
        vehicle_id: Vehicle ID
        order_id: Order ID

    Returns:
        True if vehicle can handle the order
    """
    vehicle = env.get_vehicle_by_id(vehicle_id)
    order_weight, order_volume = calculate_order_weight_volume(env, order_id)

    return (order_weight <= vehicle.capacity_weight and
            order_volume <= vehicle.capacity_volume)


# ============================================================================
# Phase 1: Order-to-Warehouse Allocation
# ============================================================================

def calculate_euclidean_distance(node1, node2) -> float:
    """Calculate Euclidean distance between two nodes using lat/lon.

    Args:
        node1: First node with lat/lon attributes
        node2: Second node with lat/lon attributes

    Returns:
        Euclidean distance
    """
    return math.sqrt((node2.lat - node1.lat)**2 + (node2.lon - node1.lon)**2)


def allocate_orders_to_warehouses(env) -> Dict[str, str]:
    """Allocate each order to the most suitable warehouse.

    Prefers warehouses that:
    1. Have all required SKUs in stock
    2. Are closest to the order destination

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Dict mapping order_id to warehouse_id
    """
    order_allocations = {}

    for order_id, order in env.orders.items():
        best_warehouse = None
        best_score = float('inf')

        for warehouse_id, warehouse in env.warehouses.items():
            # Check if warehouse has all required SKUs
            has_all_skus = True
            for sku_id, quantity in order.requested_items.items():
                if warehouse.inventory.get(sku_id, 0) < quantity:
                    has_all_skus = False
                    break

            if not has_all_skus:
                continue

            # Calculate Euclidean distance from warehouse to order destination
            warehouse_node = env.nodes[warehouse.location.id]
            order_node = env.nodes[order.destination.id]
            distance = calculate_euclidean_distance(warehouse_node, order_node)

            if distance < best_score:
                best_score = distance
                best_warehouse = warehouse_id

        # If no warehouse has all SKUs, find closest warehouse with at least some SKUs
        if best_warehouse is None:
            for warehouse_id, warehouse in env.warehouses.items():
                has_some_skus = any(
                    warehouse.inventory.get(sku_id, 0) > 0
                    for sku_id in order.requested_items.keys()
                )

                if has_some_skus:
                    warehouse_node = env.nodes[warehouse.location.id]
                    order_node = env.nodes[order.destination.id]
                    distance = calculate_euclidean_distance(warehouse_node, order_node)

                    if distance < best_score:
                        best_score = distance
                        best_warehouse = warehouse_id

        if best_warehouse:
            order_allocations[order_id] = best_warehouse

    return order_allocations


# ============================================================================
# Phase 2: Cluster Orders by Warehouse
# ============================================================================

def cluster_orders_by_warehouse(env, order_allocations: Dict[str, str]) -> Dict[str, List[str]]:
    """Group orders by their assigned warehouse.

    Args:
        env: LogisticsEnvironment instance
        order_allocations: Dict mapping order_id to warehouse_id

    Returns:
        Dict mapping warehouse_id to list of order_ids
    """
    warehouse_clusters = defaultdict(list)

    for order_id, warehouse_id in order_allocations.items():
        warehouse_clusters[warehouse_id].append(order_id)

    return dict(warehouse_clusters)



# ============================================================================
# Phase 3: Route Construction
# ============================================================================

def build_route_for_orders(env, vehicle_id: str, order_ids: List[str], warehouse_id: str,
                           adjacency_list: Dict) -> Optional[Dict]:
    """Build a route for a vehicle to deliver a set of orders.

    Uses nearest-neighbor heuristic to order deliveries.

    Args:
        env: LogisticsEnvironment instance
        vehicle_id: Vehicle ID
        order_ids: List of order IDs to deliver
        warehouse_id: Home warehouse ID
        adjacency_list: Road network adjacency list

    Returns:
        Route dict with vehicle_id and steps, or None if route cannot be built
    """
    if not order_ids:
        return None

    vehicle = env.get_vehicle_by_id(vehicle_id)
    warehouse = env.warehouses[warehouse_id]
    warehouse_node = warehouse.location.id

    # Calculate total weight and volume needed
    total_weight = 0.0
    total_volume = 0.0
    items_to_pickup = defaultdict(int)

    for order_id in order_ids:
        order_weight, order_volume = calculate_order_weight_volume(env, order_id)
        total_weight += order_weight
        total_volume += order_volume

        # Collect all SKUs needed
        order = env.orders[order_id]
        for sku_id, quantity in order.requested_items.items():
            items_to_pickup[sku_id] += quantity

    # Check if vehicle can handle the load
    if total_weight > vehicle.capacity_weight or total_volume > vehicle.capacity_volume:
        # Try to split orders if there are multiple
        if len(order_ids) > 1:
            # Return None to indicate this batch is too large
            return None
        else:
            # Single order too large for vehicle
            return None

    # Check if warehouse has all required items
    for sku_id, quantity in items_to_pickup.items():
        if warehouse.inventory.get(sku_id, 0) < quantity:
            # Not enough inventory
            return None

    # Build the route using nearest-neighbor
    # First, determine the order of deliveries
    delivery_sequence = []
    remaining_orders = order_ids.copy()
    current_node_id = warehouse_node

    while remaining_orders:
        # Find nearest unvisited order using Euclidean distance
        nearest_order = None
        nearest_distance = float('inf')

        current_node_obj = env.nodes[current_node_id]

        for order_id in remaining_orders:
            order = env.orders[order_id]
            order_node_obj = env.nodes[order.destination.id]
            distance = calculate_euclidean_distance(current_node_obj, order_node_obj)

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_order = order_id

        if nearest_order is None:
            # Cannot find any remaining order (shouldn't happen)
            return None

        delivery_sequence.append(nearest_order)
        remaining_orders.remove(nearest_order)
        current_node_id = env.orders[nearest_order].destination.id

    # Now build the actual route with proper pathfinding
    steps = []
    route_nodes = [warehouse_node]  # Start at warehouse

    # Add all delivery destinations
    for order_id in delivery_sequence:
        order = env.orders[order_id]
        route_nodes.append(order.destination.id)

    # Return to warehouse
    route_nodes.append(warehouse_node)

    # Build steps with pathfinding between consecutive nodes
    for i in range(len(route_nodes) - 1):
        start_node = route_nodes[i]
        end_node = route_nodes[i + 1]

        # Find path between start and end
        path = bfs_shortest_path(adjacency_list, start_node, end_node)

        if path is None:
            # No path found - route is invalid
            return None

        # Add steps for this segment
        for j, node_id in enumerate(path):
            # Determine what operations happen at this node
            pickups = []
            deliveries = []
            unloads = []

            # Pickup at warehouse (first node of first segment)
            if i == 0 and j == 0:
                pickups = [
                    {'warehouse_id': warehouse_id, 'sku_id': sku_id, 'quantity': quantity}
                    for sku_id, quantity in items_to_pickup.items()
                ]

            # Delivery at order destination
            if node_id == end_node and i < len(delivery_sequence):
                order_id = delivery_sequence[i]
                order = env.orders[order_id]
                deliveries = [
                    {'order_id': order_id, 'sku_id': sku_id, 'quantity': quantity}
                    for sku_id, quantity in order.requested_items.items()
                ]

            # Only add step if it's not a duplicate of the last step
            if not steps or steps[-1]['node_id'] != node_id:
                steps.append({
                    'node_id': node_id,
                    'pickups': pickups,
                    'deliveries': deliveries,
                    'unloads': unloads
                })
            elif pickups or deliveries or unloads:
                # Same node but has operations - merge with last step
                steps[-1]['pickups'].extend(pickups)
                steps[-1]['deliveries'].extend(deliveries)
                steps[-1]['unloads'].extend(unloads)

    # Calculate total route distance
    route_nodes = [step['node_id'] for step in steps]
    total_distance = env.get_route_distance(route_nodes)

    # Check if route exceeds vehicle's max distance
    if total_distance and vehicle.max_distance and total_distance > vehicle.max_distance:
        # Route too long, try to split if multiple orders
        if len(order_ids) > 1:
            return None
        else:
            # Single order but route too long - still return it as best effort
            pass

    return {
        'vehicle_id': vehicle_id,
        'steps': steps
    }


def assign_vehicles_to_orders(env, warehouse_id: str, order_ids: List[str],
                              adjacency_list: Dict) -> List[Dict]:
    """Assign vehicles from a warehouse to deliver orders.

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        order_ids: List of order IDs to deliver
        adjacency_list: Road network adjacency list

    Returns:
        List of route dicts
    """
    routes = []
    warehouse = env.warehouses[warehouse_id]
    available_vehicles = [v for v in warehouse.vehicles]
    remaining_orders = order_ids.copy()

    # Sort vehicles by capacity (largest first) for better utilization
    available_vehicles.sort(key=lambda v: v.capacity_weight, reverse=True)

    for vehicle in available_vehicles:
        if not remaining_orders:
            break

        # Try to assign as many orders as possible to this vehicle
        vehicle_orders = []

        for order_id in remaining_orders[:]:
            # Check if vehicle can handle this order
            if can_vehicle_handle_order(env, vehicle.id, order_id):
                # Try adding this order to the vehicle's batch
                test_batch = vehicle_orders + [order_id]

                # Calculate total capacity needed for this batch
                total_weight = 0.0
                total_volume = 0.0
                for oid in test_batch:
                    w, v = calculate_order_weight_volume(env, oid)
                    total_weight += w
                    total_volume += v

                # Check if batch fits in vehicle
                if (total_weight <= vehicle.capacity_weight and
                    total_volume <= vehicle.capacity_volume):
                    vehicle_orders.append(order_id)

        if vehicle_orders:
            # Build route for this vehicle
            route = build_route_for_orders(env, vehicle.id, vehicle_orders,
                                          warehouse_id, adjacency_list)
            if route:
                routes.append(route)
                # Remove assigned orders from remaining
                for order_id in vehicle_orders:
                    if order_id in remaining_orders:
                        remaining_orders.remove(order_id)

    return routes

def cluster_solver(env) -> Dict:
    """Cluster-based solver for the Robin Logistics Environment.

    Implements a three-phase approach:
    - Phase 1: Allocate each order’s SKUs to the most suitable warehouse(s) by distance and stock
    - Phase 2: Partition orders into clusters near each warehouse
    - Phase 3: Route construction with nearest-neighbor heuristic

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps
    """
    print("Starting cluster solver...")

    # Get road network for pathfinding
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Phase 1: Allocate orders to warehouses
    print("Phase 1: Allocating orders to warehouses...")
    order_allocations = allocate_orders_to_warehouses(env)
    print(f"  Allocated {len(order_allocations)} orders to warehouses")

    # Phase 2: Cluster orders by warehouse
    print("Phase 2: Clustering orders by warehouse...")
    warehouse_clusters = cluster_orders_by_warehouse(env, order_allocations)
    print(f"  Created {len(warehouse_clusters)} warehouse clusters")
    for wh_id, orders in warehouse_clusters.items():
        print(f"    {wh_id}: {len(orders)} orders")

    # Phase 3: Build routes for each warehouse cluster
    print("Phase 3: Building routes...")
    all_routes = []

    for warehouse_id, order_ids in warehouse_clusters.items():
        print(f"  Building routes for {warehouse_id} with {len(order_ids)} orders...")
        routes = assign_vehicles_to_orders(env, warehouse_id, order_ids, adjacency_list)
        all_routes.extend(routes)
        print(f"    Created {len(routes)} routes")

    solution = {"routes": all_routes}
    print(f"Cluster solver complete: {len(all_routes)} total routes")

    return solution


# Main solver function (used by dashboard and headless runners)
def my_solver(env) -> Dict:
    """Main solver function - uses cluster_solver implementation.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps
    """
    return cluster_solver(env)


if __name__ == '__main__':
    env = LogisticsEnvironment()
    solution = my_solver(env)
    print(f"\nSolution generated with {len(solution['routes'])} routes")

