#!/usr/bin/env python3

#pip install robin-logistics-env  --- Before first run install in the terminal
"""
Contestant solver for the Robin Logistics Environment.

Generates a valid solution using basic assignment and BFS-based routing.
"""
import heapq

from robin_logistics import LogisticsEnvironment
from typing import Dict, List, Optional, Tuple, Set
from collections import deque, defaultdict
import math



def get_warehouse_max_delivery_capacity(env: LogisticsEnvironment, warehouse_id: str) -> Tuple[float, float]:
    """
    Calculates the total maximum delivery capacity (weight and volume)
    of all vehicles assigned to a specific warehouse.

    This total capacity represents the upper bound on the amount of goods
    (sum of all orders) that the warehouse's fleet can handle in a single
    dispatch cycle.

    Args:
        env: The LogisticsEnvironment instance providing access to data models.
        warehouse_id: The ID of the warehouse (e.g., 'WH-1').

    Returns:
        A tuple of (total_max_weight_capacity, total_max_volume_capacity).
    """
    try:
        warehouse = env.warehouses[warehouse_id]
    except KeyError:
        print(f"Error: Warehouse ID '{warehouse_id}' not found.")
        return 0.0, 0.0

    total_max_weight = 0.0
    total_max_volume = 0.0

    # warehouse.vehicles provides a list of Vehicle objects associated with the warehouse
    for vehicle in warehouse.vehicles:
        # Summing the maximum capacity of each vehicle in the fleet
        total_max_weight += vehicle.capacity_weight
        total_max_volume += vehicle.capacity_volume

    return total_max_weight, total_max_volume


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

def dijkstra_shortest_path(start_node_id: int, end_node_id: int, env: object) -> Optional[List[int]]:
    """
    Finds the shortest path (list of node IDs) between two nodes using Dijkstra's algorithm.

    This function replaces the simpler BFS to find the true shortest path based on
    edge distances provided by env.get_distance().

    Args:
        start_node_id (int): The ID of the starting node.
        end_node_id (int): The ID of the target node.
        env (object): An environment object with methods:
                      - get_road_network_data(): returns a dict including "adjacency_list"
                      - get_distance(id1, id2): returns the cost (distance) between two ADJACENT nodes.

    Returns:
        List[int]: A list of node IDs representing the shortest path,
                   or None if no path is found.
    """
    if start_node_id == end_node_id:
        return [start_node_id]

    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Check if the nodes exist in the graph
    if start_node_id not in adjacency_list or end_node_id not in adjacency_list:
        return None

    # Priority queue: stores tuples of (distance, node_id)
    priority_queue = [(0.0, start_node_id)]

    # Distance map: Stores the shortest distance found so far from the start node. (g_score)
    distance: Dict[int, float] = {node_id: math.inf for node_id in adjacency_list}
    distance[start_node_id] = 0.0

    # Predecessor map: Stores the node immediately preceding the current node in the shortest path.
    predecessors: Dict[int, int] = {}

    # Dijkstra's Algorithm
    while priority_queue:
        # Get the node with the smallest known distance
        current_dist, current_node_id = heapq.heappop(priority_queue)

        # Optimization: Skip if we've found a shorter path already
        if current_dist > distance[current_node_id]:
            continue

        # Goal Check: We found the shortest path to the target node
        if current_node_id == end_node_id:
            # Reconstruct the path by backtracking
            path = []
            at = end_node_id
            # Backtrack from end to start using the predecessor map
            while at is not None:
                path.append(at)
                at = predecessors.get(at)

            # The path is constructed backwards, so reverse it
            return path[::-1]

        # Explore neighbors
        for neighbor_id in adjacency_list.get(current_node_id, []):
            try:
                # The cost of the edge from current to neighbor (using env's cost function)
                edge_cost = env.get_distance(current_node_id, neighbor_id)
            except Exception:
                # Skip if distance calculation fails
                continue

            # Tentative distance: distance from start to neighbor through current
            tentative_dist = distance[current_node_id] + edge_cost

            # If this new path to the neighbor is shorter
            if tentative_dist < distance.get(neighbor_id, math.inf):
                # Update distance
                distance[neighbor_id] = tentative_dist
                # Update predecessor (KEY STEP for path reconstruction)
                predecessors[neighbor_id] = current_node_id
                # Add/Update the neighbor in the priority queue
                heapq.heappush(priority_queue, (tentative_dist, neighbor_id))

    # If the loop finishes and the end node hasn't been reached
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


def calculate_batch_load_for_warehouse(env: LogisticsEnvironment, order_ids: List[str], warehouse_id: str,
                                       allocation_map: Dict[str, Dict[str, Dict[str, int]]]) -> Tuple[
    float, float, Dict[str, int]]:
    """
    Calculates the total load (weight, volume) and required pickups for a batch of orders
    ONLY considering items allocated from the specified warehouse.
    """
    total_weight = 0.0
    total_volume = 0.0
    items_to_pickup = defaultdict(int)

    for order_id in order_ids:
        # Get all SKUs this warehouse is responsible for in this order
        skus_to_deliver = allocation_map.get(order_id, {}).get(warehouse_id, {})

        for sku_id, quantity in skus_to_deliver.items():
            sku_w, sku_v = calculate_sku_weight_volume(env, sku_id, quantity)
            total_weight += sku_w
            total_volume += sku_v
            items_to_pickup[sku_id] += quantity

    return total_weight, total_volume, dict(items_to_pickup)


# ============================================================================
# Phase 1: Order-to-Warehouse Allocation
# ============================================================================

def calculate_distance(start_node_id, end_node_id, env) -> float:
    """
    Finds the shortest path distance between two nodes using Dijkstra's algorithm.

    This is necessary because env.get_distance only works for adjacent nodes,
    meaning a suitable heuristic for A* (h(n)) cannot be calculated.

    Args:
        start_node_id (int): The ID of the starting node.
        end_node_id (int): The ID of the target node.
        env (object): An environment object with methods:
                      - get_road_network_data(): returns a dict including "adjacency_list"
                      - get_distance(id1, id2): returns the cost (distance) between two ADJACENT nodes.

    Returns:
        float: The shortest distance, or infinity (math.inf) if no path is found.
    """
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Check if the nodes exist in the graph
    if start_node_id not in adjacency_list or end_node_id not in adjacency_list:
        return math.inf

    # Priority queue: stores tuples of (distance, node_id)
    # We start with the distance from the start node to itself, which is 0.
    priority_queue = [(0.0, start_node_id)]

    # Distance map: Stores the shortest distance found so far from the start node to all others.
    # This is equivalent to the g_score in A*.
    distance = {node_id: math.inf for node_id in adjacency_list}
    distance[start_node_id] = 0.0

    # Dijkstra's Algorithm (A* with h(n) = 0)
    while priority_queue:
        # Get the node with the smallest known distance
        current_dist, current_node_id = heapq.heappop(priority_queue)

        # Optimization: If we've found a shorter path to this node already, skip it.
        # This handles stale entries in the priority queue.
        if current_dist > distance[current_node_id]:
            continue

        # Goal Check: We found the shortest path to the target node
        if current_node_id == end_node_id:
            return current_dist

        # Explore neighbors
        if current_node_id in adjacency_list:
            for neighbor_id in adjacency_list.get(current_node_id, []):

                # The cost of the edge from current to neighbor
                # This is the ONLY place env.get_distance is used.
                try:
                    edge_cost = env.get_distance(current_node_id, neighbor_id)
                except Exception:
                    # Handle cases where distance calculation might fail for some reason
                    continue

                    # Tentative distance: distance from start to neighbor through current
                tentative_dist = distance[current_node_id] + edge_cost

                # If this new path to the neighbor is shorter than the currently known path
                if tentative_dist < distance.get(neighbor_id, math.inf):
                    # Update the shortest distance found for the neighbor
                    distance[neighbor_id] = tentative_dist

                    # Add/Update the neighbor in the priority queue
                    # In Dijkstra's, f(n) = g(n) + h(n) becomes just g(n) (the distance).
                    heapq.heappush(priority_queue, (tentative_dist, neighbor_id))

    # If the loop finishes and the end node hasn't been reached
    return math.inf


def calculate_sku_weight_volume(env: LogisticsEnvironment, sku_id: str, quantity: int) -> Tuple[float, float]:
    """Calculate total weight and volume for a given SKU quantity."""
    sku = env.skus[sku_id]
    return sku.weight * quantity, sku.volume * quantity


# ============================================================================
# Phase 1: Order-to-Warehouse Allocation (UPDATED WITH PENALTY SCORING)
# ============================================================================

def allocate_orders_to_warehouses(env: LogisticsEnvironment) -> Dict[str, Dict[str, Dict[str, int]]]:
    """
    Allocates each item of an order to a warehouse, prioritizing single-warehouse
    fulfillment, constrained by inventory and total fleet capacity.

    Uses a combined scoring function (Distance + Load Penalty) to encourage
    balanced distribution of orders and prioritize the farthest orders first.

    Returns: {order_id: {warehouse_id: {sku_id: quantity}}}
    """
    # --- Scoring Constants ---
    ALPHA_DISTANCE = 1.0  # Weight given to the shortest road distance
    BETA_LOAD_PENALTY = 60.0  # Weight given to the warehouse's current load factor
    # A higher BETA means load balancing is more important than distance.
    # -------------------------

    # 1. Pre-calculate the total max capacity for each warehouse fleet
    warehouse_max_capacity: Dict[str, Tuple[float, float]] = {
        wh_id: get_warehouse_max_delivery_capacity(env, wh_id)
        for wh_id in env.warehouses.keys()
    }

    # 2. Track the running total weight/volume allocated to each warehouse
    # Format: [current_total_weight, current_total_volume]
    warehouse_current_load = defaultdict(lambda: [0.0, 0.0])

    # 3. Final allocation structure: {order_id: {warehouse_id: {sku_id: quantity}}}
    order_item_allocations = defaultdict(lambda: defaultdict(dict))

    # --- SORT ORDERS BY DISTANCE (FARTHEST FIRST) ---
    order_distances = {}

    for order_id, order in env.orders.items():
        min_distance = float('inf')
        order_node = env.nodes[order.destination.id]

        # Find the shortest distance to a warehouse that has the necessary inventory
        for warehouse_id, warehouse in env.warehouses.items():
            warehouse_node = env.nodes[warehouse.location.id]

            # Simple check: Does warehouse have all SKUs?
            has_all_skus = all(
                warehouse.inventory.get(sku_id, 0) >= quantity for sku_id, quantity in order.requested_items.items())

            if has_all_skus:
                # Use road distance for accurate sorting
                distance = calculate_distance(warehouse_node.id, order_node.id, env)
                min_distance = min(min_distance, distance)

        # Store the min distance (or 0 if truly impossible to allocate anywhere)
        order_distances[order_id] = min_distance if min_distance != float('inf') else 0

    # Create a list of orders sorted by distance (FARTHEST FIRST)
    sorted_orders = sorted(
        env.orders.items(),
        key=lambda item: order_distances.get(item[0], 0),
        reverse=True  # Farthest orders (highest distance score) come first
    )
    # ---------------------------------------------------

    # Replace the iteration over env.orders.items() with the sorted list
    for order_id, order in sorted_orders:
        order_weight, order_volume = calculate_order_weight_volume(env, order_id)

        # --- PHASE A: Attempt Single-Warehouse Fulfillment (Priority 1) ---

        best_single_warehouse: Optional[str] = None
        best_score = float('inf')  # Now tracking combined score, not just distance

        for warehouse_id, warehouse in env.warehouses.items():
            # Check 1: Inventory (Must have ALL SKUs)
            has_all_skus = True
            for sku_id, quantity in order.requested_items.items():
                if warehouse.inventory.get(sku_id, 0) < quantity:
                    has_all_skus = False
                    break
            if not has_all_skus:
                continue

            # Check 2: FLEET CAPACITY (Must fit ENTIRE order load)
            max_w, max_v = warehouse_max_capacity[warehouse_id]
            current_w, current_v = warehouse_current_load[warehouse_id]

            # Skip if max capacity is 0 (no vehicles)
            if max_w == 0 or max_v == 0:
                continue

            if (current_w + order_weight > max_w or
                    current_v + order_volume > max_v):
                continue

            # Check 3: Distance Scoring + Load Penalty
            warehouse_node = env.nodes[warehouse.location.id]
            order_node = env.nodes[order.destination.id]
            distance = calculate_distance(warehouse_node.id, order_node.id, env)

            if distance == math.inf:
                continue

            # Calculate Load Factor (Weight only, as primary constraint)
            load_factor = current_w / max_w

            # Combined Score: Alpha*Distance + Beta*LoadPenalty
            current_score = (ALPHA_DISTANCE * distance) + (BETA_LOAD_PENALTY * load_factor)

            if current_score < best_score:
                best_score = current_score
                best_single_warehouse = warehouse_id

        # If a single best warehouse was found, assign the whole order and continue
        if best_single_warehouse:
            # Assignment
            wh_id = best_single_warehouse
            order_item_allocations[order_id][wh_id] = dict(order.requested_items)

            # Update running load
            warehouse_current_load[wh_id][0] += order_weight
            warehouse_current_load[wh_id][1] += order_volume
            continue  # Move to the next order

        # --- PHASE B: Item-by-Item Split Fulfillment (Priority 2) ---

        # If we reach here, single-warehouse fulfillment failed (inventory or capacity).
        # We must try to split the order.

        # --- SORT ITEMS BY WEIGHT (HEAVIEST FIRST) ---
        items_to_sort = []
        for sku_id, quantity in order.requested_items.items():
            sku_w, sku_v = calculate_sku_weight_volume(env, sku_id, quantity)
            items_to_sort.append((sku_w, sku_id, quantity))

        # Sort: descending by total weight (index 0)
        sorted_requested_items = sorted(items_to_sort, key=lambda x: x[0], reverse=True)
        # ---------------------------------------------------

        # Track load added by current order during the split process
        order_split_load = defaultdict(lambda: [0.0, 0.0])

        # Iterate over sorted list (heaviest items first)
        for sku_w, sku_id, quantity in sorted_requested_items:
            # Calculate volume (or use the original calculation)
            sku_w, sku_v = calculate_sku_weight_volume(env, sku_id, quantity)

            best_sku_warehouse: Optional[str] = None
            best_sku_score = float('inf')  # Now tracking combined score, not just distance

            for warehouse_id, warehouse in env.warehouses.items():

                # Check 1: Inventory (Must have ENOUGH of THIS SKU)
                if warehouse.inventory.get(sku_id, 0) < quantity:
                    continue

                # Check 2: FLEET CAPACITY (Must fit THIS SKU load)
                max_w, max_v = warehouse_max_capacity[warehouse_id]
                current_w_total = warehouse_current_load[warehouse_id][0] + order_split_load[warehouse_id][0]
                current_v_total = warehouse_current_load[warehouse_id][1] + order_split_load[warehouse_id][1]

                # Skip if max capacity is 0 (no vehicles)
                if max_w == 0 or max_v == 0:
                    continue

                if (current_w_total + sku_w > max_w or
                        current_v_total + sku_v > max_v):
                    continue

                # Check 3: Distance Scoring + Load Penalty
                warehouse_node = env.nodes[warehouse.location.id]
                order_node = env.nodes[order.destination.id]
                distance = calculate_distance(warehouse_node.id, order_node.id, env)

                if distance == math.inf:
                    continue

                # Calculate Load Factor
                load_factor = current_w_total / max_w

                # Combined Score: Alpha*Distance + Beta*LoadPenalty
                current_score = (ALPHA_DISTANCE * distance) + (BETA_LOAD_PENALTY * load_factor)

                if current_score < best_sku_score:
                    best_sku_score = current_score
                    best_sku_warehouse = warehouse_id

            # Assignment of the SKU
            if best_sku_warehouse:
                wh_id = best_sku_warehouse

                # Record the allocation of the SKU quantity
                order_item_allocations[order_id][wh_id][sku_id] = quantity

                # Update split tracking (for checks within this order loop)
                order_split_load[wh_id][0] += sku_w
                order_split_load[wh_id][1] += sku_v

            else:
                # Critical: If we cannot fulfill an item, log an error or warning
                print(f"WARNING: SKU {sku_id} for Order {order_id} could not be allocated.")

        # FINAL Update running load with the combined load from the split order
        for wh_id, load in order_split_load.items():
            warehouse_current_load[wh_id][0] += load[0]
            warehouse_current_load[wh_id][1] += load[1]

    return dict(order_item_allocations)

# ============================================================================
# Phase 2: Cluster Orders by Warehouse (UPDATED)
# ============================================================================

def cluster_orders_by_warehouse(env, order_item_allocations: Dict[str, Dict[str, Dict[str, int]]]) -> Dict[
    str, List[str]]:
    """
    Group orders that are served by each warehouse (even partially).

    Args:
        env: LogisticsEnvironment instance
        order_item_allocations: Dict mapping order_id -> warehouse_id -> sku_id -> quantity

    Returns:
        Dict mapping warehouse_id to list of unique order_ids it serves.
    """
    warehouse_clusters = defaultdict(set)  # Use a set to ensure unique order IDs

    # Iterate through the full allocation map
    for order_id, wh_allocations in order_item_allocations.items():
        for warehouse_id in wh_allocations.keys():
            warehouse_clusters[warehouse_id].add(order_id)

    # Convert sets to lists
    return {wh_id: list(orders) for wh_id, orders in warehouse_clusters.items()}


# ============================================================================
# Phase 3: Route Construction (UPDATED)
# ============================================================================

def build_route_for_orders(env, vehicle_id: str, order_ids: List[str], warehouse_id: str,
                           adjacency_list: Dict, order_item_allocations: Dict[str, Dict[str, Dict[str, int]]]) -> \
Optional[Dict]:
    """
    Build a route for a vehicle to deliver a set of orders, only picking up
    items allocated to this warehouse and vehicle.
    """
    if not order_ids:
        return None

    vehicle = env.get_vehicle_by_id(vehicle_id)
    warehouse = env.warehouses[warehouse_id]
    warehouse_node = warehouse.location.id

    # 1. Calculate the required load and pickup items for this specific batch
    # The load and pickup items MUST only include SKUs allocated to this warehouse_id
    total_weight = 0.0
    total_volume = 0.0
    items_to_pickup = defaultdict(int)

    # Dictionary to quickly look up items to deliver per order
    order_deliveries: Dict[str, Dict[str, int]] = {}

    for order_id in order_ids:
        # Items allocated to be picked up from THIS warehouse for this order
        skus_to_pickup = order_item_allocations.get(order_id, {}).get(warehouse_id, {})

        # Skip this order if this warehouse isn't delivering anything for it
        if not skus_to_pickup:
            continue

        order_deliveries[order_id] = skus_to_pickup  # Store for step creation later

        for sku_id, quantity in skus_to_pickup.items():
            sku_w, sku_v = calculate_sku_weight_volume(env, sku_id, quantity)
            total_weight += sku_w
            total_volume += sku_v
            items_to_pickup[sku_id] += quantity  # Total pickup for the vehicle

    # Update order_ids to only include those we are actually serving from this batch
    delivery_order_ids = list(order_deliveries.keys())

    if not delivery_order_ids:
        return None  # No items to deliver in this batch from this warehouse

    # 2. Check if vehicle can handle the load (redundant but good check for safety)
    if total_weight > vehicle.capacity_weight or total_volume > vehicle.capacity_volume:
        return None

    # 3. Check if warehouse has all required items (should pass due to Phase 1)
    for sku_id, quantity in items_to_pickup.items():
        if warehouse.inventory.get(sku_id, 0) < quantity:
            return None

    # 4. Build the route using nearest-neighbor heuristic
    delivery_sequence = []
    remaining_orders = delivery_order_ids.copy()
    current_node_id = warehouse_node

    while remaining_orders:
        nearest_order = None
        nearest_distance = float('inf')

        for order_id in remaining_orders:
            order = env.orders[order_id]
            order_node_obj = env.nodes[order.destination.id]
            distance = calculate_distance(current_node_id, order_node_obj.id, env)

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_order = order_id

        if nearest_order is None:
            return None

        delivery_sequence.append(nearest_order)
        remaining_orders.remove(nearest_order)
        current_node_id = env.orders[nearest_order].destination.id

    # 5. Build the actual route with pathfinding
    steps = []
    route_nodes_sequence = [warehouse_node] + [env.orders[oid].destination.id for oid in delivery_sequence] + [
        warehouse_node]

    for i in range(len(route_nodes_sequence) - 1):
        start_node = route_nodes_sequence[i]
        end_node = route_nodes_sequence[i + 1]

        path = dijkstra_shortest_path(start_node, end_node, env)
        if path is None:
            return None

        for j, node_id in enumerate(path):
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
            is_delivery_segment = i < len(delivery_sequence)
            if is_delivery_segment and node_id == end_node:
                order_id = delivery_sequence[i]
                # Use the calculated delivery items for this specific order/warehouse combination
                delivery_skus = order_deliveries.get(order_id, {})

                if delivery_skus:
                    deliveries = [
                        {'order_id': order_id, 'sku_id': sku_id, 'quantity': quantity}
                        for sku_id, quantity in delivery_skus.items()
                    ]

            # Append or merge step
            if not steps or steps[-1]['node_id'] != node_id:
                steps.append({
                    'node_id': node_id,
                    'pickups': pickups,
                    'deliveries': deliveries,
                    'unloads': unloads
                })
            elif pickups or deliveries or unloads:
                # Merge operations if it's the same node
                steps[-1]['pickups'].extend(pickups)
                steps[-1]['deliveries'].extend(deliveries)
                steps[-1]['unloads'].extend(unloads)

    # Calculate total route distance and check against max_distance
    route_nodes = [step['node_id'] for step in steps]
    total_distance = env.get_route_distance(route_nodes)

    if total_distance and vehicle.max_distance and total_distance > vehicle.max_distance:
        return None

    return {
        'vehicle_id': vehicle_id,
        'steps': steps
    }


def assign_vehicles_to_orders(env, warehouse_id: str, order_ids: List[str],
                              adjacency_list: Dict, order_item_allocations: Dict[str, Dict[str, Dict[str, int]]]) -> \
List[Dict]:
    """
    Assign vehicles from a warehouse to deliver items for a list of orders.
    The load is calculated based on the items allocated to this warehouse.
    """
    routes = []
    warehouse = env.warehouses[warehouse_id]
    available_vehicles = [v for v in warehouse.vehicles]
    remaining_orders = order_ids.copy()

    available_vehicles.sort(key=lambda v: v.capacity_weight, reverse=True)

    for vehicle in available_vehicles:
        if not remaining_orders:
            break

        # Greedy assignment: build the largest possible batch for this vehicle
        vehicle_orders = []

        for order_id in remaining_orders[:]:
            test_batch = vehicle_orders + [order_id]

            # Calculate total capacity needed for this batch, ONLY for items from THIS warehouse
            total_weight, total_volume, _ = calculate_batch_load_for_warehouse(
                env, test_batch, warehouse_id, order_item_allocations
            )

            # Check if batch fits in vehicle
            if (total_weight <= vehicle.capacity_weight and
                    total_volume <= vehicle.capacity_volume):
                vehicle_orders.append(order_id)

        if vehicle_orders:
            # Build route for this vehicle, passing the full allocation map
            route = build_route_for_orders(env, vehicle.id, vehicle_orders,
                                           warehouse_id, adjacency_list, order_item_allocations)
            if route:
                routes.append(route)
                # Remove assigned orders from remaining list
                for order_id in vehicle_orders:
                    if order_id in remaining_orders:
                        remaining_orders.remove(order_id)

    return routes


def cluster_solver(env) -> Dict:
    """Cluster-based solver for the Robin Logistics Environment."""
    print("Starting cluster solver...")

    # Get road network for pathfinding
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Phase 1: Allocate orders to warehouses
    print("Phase 1: Allocating orders to warehouses...")
    # New allocation returns the nested item-level fulfillment plan
    order_item_allocations = allocate_orders_to_warehouses(env)
    print(f"  Allocated {len(order_item_allocations)} orders (partially or wholly) to warehouses")

    # Phase 2: Cluster orders by warehouse
    print("Phase 2: Clustering orders by warehouse...")
    # New clustering logic handles the nested allocation map
    warehouse_clusters = cluster_orders_by_warehouse(env, order_item_allocations)
    print(f"  Created {len(warehouse_clusters)} warehouse clusters")
    for wh_id, orders in warehouse_clusters.items():
        print(f"    {wh_id}: {len(orders)} orders")

    # Phase 3: Build routes for each warehouse cluster
    print("Phase 3: Building routes...")
    all_routes = []

    for warehouse_id, order_ids in warehouse_clusters.items():
        print(f"  Building routes for {warehouse_id} with {len(order_ids)} orders...")
        # Pass the full item allocation map to Phase 3
        routes = assign_vehicles_to_orders(env, warehouse_id, order_ids, adjacency_list, order_item_allocations)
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
    #print(solution)
    print(env.get_solution_statistics(solution))

