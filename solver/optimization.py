from collections import defaultdict
from typing import List, Optional, Dict

from solver import dijkstra_shortest_path, bfs_shortest_path, calculate_order_weight_volume, haversine_distance


def calculate_route_distance(env, route: List[str], start_node_id: int) -> float:
    """Calculate total distance for a route.

    Optimized version that caches node coordinates.

    Args:
        env: LogisticsEnvironment instance
        route: List of order IDs
        start_node_id: Starting node

    Returns:
        Total distance
    """
    if not route:
        return 0.0

    total_distance = 0.0
    current_node = start_node_id
    curr_obj = env.nodes[current_node]
    curr_lat, curr_lon = curr_obj.lat, curr_obj.lon

    for order_id in route:
        order_node = env.orders[order_id].destination.id
        order_obj = env.nodes[order_node]
        order_lat, order_lon = order_obj.lat, order_obj.lon

        distance = haversine_distance(curr_lat, curr_lon, order_lat, order_lon)
        total_distance += distance

        current_node = order_node
        curr_lat, curr_lon = order_lat, order_lon

    # Return to depot
    depot_obj = env.nodes[start_node_id]
    total_distance += haversine_distance(curr_lat, curr_lon, depot_obj.lat, depot_obj.lon)

    return total_distance


def construct_route_steps_solver21(env, vehicle_id: str, ordered_order_ids: List[str],
                                   warehouse_id: str, adjacency_list: Dict,
                                   pickup_ops_by_wh_id: Dict[str, List[Dict]] = None) -> Optional[Dict]:
    """Construct route steps using solver 21's first-visit-only approach.

    This is more robust than the original approach as it only assigns operations
    to a node the FIRST time it's visited, preventing errors from routes with loops.

    Args:
        env: LogisticsEnvironment instance
        vehicle_id: Vehicle ID
        ordered_order_ids: Ordered list of order IDs
        warehouse_id: Warehouse ID
        adjacency_list: Road network
        pickup_ops_by_wh_id: Optional pre-computed pickup operations by warehouse

    Returns:
        Route dict or None if infeasible
    """
    if not ordered_order_ids:
        return None

    warehouse = env.warehouses[warehouse_id]
    home_warehouse_node_id = warehouse.location.id
    vehicle = env.get_vehicle_by_id(vehicle_id)

    # Check capacity
    total_weight = 0.0
    total_volume = 0.0
    for order_id in ordered_order_ids:
        w, v = calculate_order_weight_volume(env, order_id)
        total_weight += w
        total_volume += v

    EPSILON = 1e-6

    if (total_weight > vehicle.capacity_weight + EPSILON or
            total_volume > vehicle.capacity_volume + EPSILON):
        return None

    # Build pickups and deliveries by node
    pickups_by_node = defaultdict(list)
    deliveries_by_node = defaultdict(list)

    if pickup_ops_by_wh_id:
        # Use pre-computed pickups (from inventory-aware sourcing)
        for wh_id, ops in pickup_ops_by_wh_id.items():
            node_id = env.warehouses[wh_id].location.id
            pickups_by_node[node_id].extend(ops)
    else:
        # Build pickups at home warehouse
        for order_id in ordered_order_ids:
            order = env.orders[order_id]
            for sku_id, qty in order.requested_items.items():
                pickups_by_node[home_warehouse_node_id].append({
                    'warehouse_id': warehouse_id,
                    'sku_id': sku_id,
                    'quantity': qty
                })

    # Build deliveries
    for order_id in ordered_order_ids:
        order = env.orders[order_id]
        node_id = order.destination.id
        for sku_id, qty in order.requested_items.items():
            deliveries_by_node[node_id].append({
                'order_id': order_id,
                'sku_id': sku_id,
                'quantity': qty
            })

    # Get delivery nodes in order
    delivery_nodes = [env.orders[oid].destination.id for oid in ordered_order_ids]

    # Build tour: home -> pickups -> deliveries -> home
    # For simplicity, we'll pick up from home warehouse first, then deliver
    tour_waypoints = delivery_nodes
    tour_sequence = [home_warehouse_node_id] + tour_waypoints + [home_warehouse_node_id]

    # Construct steps with first-visit-only logic
    final_steps = []
    full_path_node_ids = []
    actions_assigned_nodes = set()

    # Handle the very first step at the home warehouse
    start_node = tour_sequence[0]
    full_path_node_ids.append(start_node)

    p = pickups_by_node.get(start_node, [])
    d = deliveries_by_node.get(start_node, [])
    if p or d:
        actions_assigned_nodes.add(start_node)
    final_steps.append({'node_id': start_node, 'pickups': p, 'deliveries': d, 'unloads': []})

    # Process each segment of the tour
    for i in range(len(tour_sequence) - 1):
        start_node = tour_sequence[i]
        end_node = tour_sequence[i + 1]

        if start_node == end_node:
            continue

        # Find path between nodes
        path_segment = bfs_shortest_path(start_node, end_node, adjacency_list)
        if not path_segment:
            return None

        # Iterate through the path, skipping the first node
        for node_id in path_segment[1:]:
            if full_path_node_ids and node_id == full_path_node_ids[-1]:
                continue

            full_path_node_ids.append(node_id)

            # Only assign actions if we haven't been to this node before
            if node_id not in actions_assigned_nodes:
                p = pickups_by_node.get(node_id, [])
                d = deliveries_by_node.get(node_id, [])
                if p or d:
                    actions_assigned_nodes.add(node_id)
                final_steps.append({'node_id': node_id, 'pickups': p, 'deliveries': d, 'unloads': []})
            else:
                # Just a pass-through node
                final_steps.append({'node_id': node_id, 'pickups': [], 'deliveries': [], 'unloads': []})

    # Calculate total distance
    total_distance = env.get_route_distance(full_path_node_ids)

    # Check distance constraint
    if total_distance > vehicle.max_distance:
        return None

    return {
        'vehicle_id': vehicle_id,
        'steps': final_steps
    }


def construct_route_steps(env, vehicle_id: str, ordered_order_ids: List[str],
                          warehouse_id: str, adjacency_list: Dict) -> Optional[Dict]:
    """Construct detailed route steps with pickups and deliveries.

    Args:
        env: LogisticsEnvironment instance
        vehicle_id: Vehicle ID
        ordered_order_ids: Ordered list of order IDs
        warehouse_id: Warehouse ID
        adjacency_list: Road network

    Returns:
        Route dict or None if infeasible
    """
    if not ordered_order_ids:
        return None

    warehouse = env.warehouses[warehouse_id]
    warehouse_node = warehouse.location.id
    vehicle = env.get_vehicle_by_id(vehicle_id)

    # Check capacity
    total_weight = 0.0
    total_volume = 0.0
    for order_id in ordered_order_ids:
        w, v = calculate_order_weight_volume(env, order_id)
        total_weight += w
        total_volume += v

    # Add a small tolerance for floating point errors (0.1%)
    weight_tolerance = vehicle.capacity_weight * 0.001
    volume_tolerance = vehicle.capacity_volume * 0.001

    if (total_weight > vehicle.capacity_weight + weight_tolerance or
            total_volume > vehicle.capacity_volume + volume_tolerance):
        return None

    # Build pickups at warehouse
    pickups = []
    for order_id in ordered_order_ids:
        order = env.orders[order_id]
        for sku_id, qty in order.requested_items.items():
            pickups.append({
                'warehouse_id': warehouse_id,
                'sku_id': sku_id,
                'quantity': qty,
                'order_id': order_id
            })

    # Build steps
    steps = []

    # Step 1: Pickup at warehouse
    steps.append({
        'node_id': warehouse_node,
        'pickups': pickups,
        'deliveries': [],
        'unloads': []
    })

    # Steps 2+: Deliveries
    for order_id in ordered_order_ids:
        order = env.orders[order_id]
        deliveries = []
        for sku_id, qty in order.requested_items.items():
            deliveries.append({
                'sku_id': sku_id,
                'quantity': qty,
                'order_id': order_id
            })

        # Find path from previous node to this delivery
        prev_node = steps[-1]['node_id']
        delivery_node = order.destination.id

        if prev_node != delivery_node:
            path = dijkstra_shortest_path(env, adjacency_list, prev_node, delivery_node)
            if not path:
                path = bfs_shortest_path(prev_node, delivery_node, adjacency_list)

            if not path:
                return None  # No path found

            # Add intermediate nodes
            for node_id in path[1:]:
                if node_id == delivery_node:
                    steps.append({
                        'node_id': node_id,
                        'pickups': [],
                        'deliveries': deliveries,
                        'unloads': []
                    })
                else:
                    steps.append({
                        'node_id': node_id,
                        'pickups': [],
                        'deliveries': [],
                        'unloads': []
                    })
        else:
            # Already at delivery location
            # Check if the last step has pickups (i.e., it's the warehouse pickup step)
            # If so, we need to create a new step for the delivery
            if steps[-1]['pickups']:
                # Create a new step at the same location for delivery
                steps.append({
                    'node_id': delivery_node,
                    'pickups': [],
                    'deliveries': deliveries,
                    'unloads': []
                })
            else:
                # Safe to add deliveries to the last step
                steps[-1]['deliveries'].extend(deliveries)

    # Return to warehouse
    last_node = steps[-1]['node_id']
    if last_node != warehouse_node:
        path = dijkstra_shortest_path(env, adjacency_list, last_node, warehouse_node)
        if not path:
            path = bfs_shortest_path(last_node, warehouse_node, adjacency_list)

        if not path:
            # Cannot find path back to warehouse - route is infeasible
            return None

        for node_id in path[1:]:
            steps.append({
                'node_id': node_id,
                'pickups': [],
                'deliveries': [],
                'unloads': []
            })

    return {
        'vehicle_id': vehicle_id,
        'steps': steps
    }