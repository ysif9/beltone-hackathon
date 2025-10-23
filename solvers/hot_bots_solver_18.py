"""
Contestant solver for the Robin Logistics Environment.

Generates a valid solution using basic assignment and dijkstra-based routing.
"""
import functools
import heapq
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from robin_logistics import LogisticsEnvironment
from sklearn.cluster import KMeans

# ============================================================================
# Helper Functions
# ============================================================================

def dijkstra_shortest_path(env, adjacency_list: Dict, start_node: int, end_node: int) -> Optional[List[int]]:
    """Find shortest path between two nodes using Dijkstra's algorithm.

    Args:
        env: LogisticsEnvironment instance (for distance calculations)
        adjacency_list: Graph adjacency list
        start_node: Starting node ID
        end_node: Target node ID

    Returns:
        List of node IDs representing the shortest path, or None if no path exists
    """
    if start_node == end_node:
        return [start_node]

    if start_node not in adjacency_list:
        return None

    # Priority queue: (distance, current_node)
    pq = [(0, start_node)]
    # Track distances to each node
    distances = {start_node: 0}
    # Track previous node in optimal path
    previous = {start_node: None}
    # Track visited nodes
    visited = set()

    while pq:
        current_distance, current_node = heapq.heappop(pq)

        # Skip if already visited
        if current_node in visited:
            continue

        visited.add(current_node)

        # Found the target
        if current_node == end_node:
            # Reconstruct path
            path = []
            node = end_node
            while node is not None:
                path.append(node)
                node = previous[node]
            return list(reversed(path))

        # Explore neighbors
        for neighbor in adjacency_list.get(current_node, []):
            if neighbor in visited:
                continue

            # Calculate distance to neighbor using actual road distance
            edge_distance = env.get_distance(current_node, neighbor)
            if edge_distance is None:
                # If distance not in cache, this edge doesn't exist in road network
                continue  # Skip instead of using Euclidean fallback

            new_distance = current_distance + edge_distance

            # Update if we found a shorter path
            if neighbor not in distances or new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = current_node
                heapq.heappush(pq, (new_distance, neighbor))

    # No path found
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
# Binary Tree K-Means Clustering (from improvement.md)
# ============================================================================

# Global variables for traverse function
_cluster_counter = 0
_cluster_list = []
_cluster_table = []


class BinaryTreeNode:
    """Binary Tree Node for K-Means Clustering with volume constraints.

    Implements Algorithm 1 (BT-Insert) from improvement.md.
    """

    def __init__(self, data: List[str], env, volume_constraint: float = 2.8):
        """Initialize a binary tree node with order data.

        Args:
            data: List of order IDs
            env: LogisticsEnvironment instance
            volume_constraint: Maximum volume in m³ for a cluster (default 2.8)
        """
        self.left = None
        self.right = None
        self.data = data
        self.env = env
        self.volume_constraint = volume_constraint
        self.branch = None
        self.vol_cbm_branch = None
        self.weight_branch = None

        if len(data) > 1:
            # Perform clustering and create branches
            self.branch, self.vol_cbm_branch, self.weight_branch = self._cluster_func(data)
            self._insert_func(self.branch, self.vol_cbm_branch, self.weight_branch)

    def _cluster_func(self, order_ids: List[str]) -> Tuple[List[List[str]], List[float], List[float]]:
        """Perform K-Means clustering on orders with k=2.

        Args:
            order_ids: List of order IDs to cluster

        Returns:
            Tuple of (branch clusters, volumes per cluster, weights per cluster)
        """
        # Extract order locations (lat, lon) for clustering
        locations = []
        for order_id in order_ids:
            order = self.env.orders[order_id]
            node = self.env.nodes[order.destination.id]
            locations.append([node.lat, node.lon])

        locations_array = np.array(locations)

        # Perform K-Means clustering with k=2 and random_state=0
        kmeans = KMeans(n_clusters=2, random_state=0, n_init=10)
        labels = kmeans.fit_predict(locations_array)

        # Split orders into two clusters
        cluster_0 = [order_ids[i] for i in range(len(order_ids)) if labels[i] == 0]
        cluster_1 = [order_ids[i] for i in range(len(order_ids)) if labels[i] == 1]

        branch = [cluster_0, cluster_1]

        # Calculate volume and weight for each cluster
        vol_cbm_branch = []
        weight_branch = []

        for cluster in branch:
            total_volume = 0.0
            total_weight = 0.0
            for order_id in cluster:
                weight, volume = calculate_order_weight_volume(self.env, order_id)
                total_volume += volume
                total_weight += weight
            vol_cbm_branch.append(total_volume)
            weight_branch.append(total_weight)

        return branch, vol_cbm_branch, weight_branch

    def _insert_func(self, branch: List[List[str]], vol_cbm_branch: List[float],
                     weight_branch: List[float]):
        """Insert function that recursively creates tree nodes based on volume constraints.

        Implements the INSERT_FUNC from Algorithm 1 in improvement.md.

        Args:
            branch: List of two clusters (cluster_0, cluster_1)
            vol_cbm_branch: List of volumes for each cluster
            weight_branch: List of weights for each cluster
        """
        # Check if both clusters exceed the volume constraint
        if max(vol_cbm_branch[0], vol_cbm_branch[1]) <= self.volume_constraint:
            # Both clusters are within constraint, no need to split further
            return

        # Check cluster 0
        if vol_cbm_branch[0] <= self.volume_constraint:
            # Cluster 0 is within constraint, don't split it
            pass
        else:
            # Cluster 0 exceeds constraint, create left child
            if len(branch[0]) > 1:
                self.left = BinaryTreeNode(branch[0], self.env, self.volume_constraint)

        # Check cluster 1
        if vol_cbm_branch[1] <= self.volume_constraint:
            # Cluster 1 is within constraint, don't split it
            pass
        else:
            # Cluster 1 exceeds constraint, create right child
            if len(branch[1]) > 1:
                self.right = BinaryTreeNode(branch[1], self.env, self.volume_constraint)


def traverse_tree(node: Optional[BinaryTreeNode]) -> int:
    """Traverse the binary tree and collect valid clusters.

    Implements Algorithm 2 (Traverse-Node) from improvement.md.

    Args:
        node: BinaryTreeNode to traverse

    Returns:
        Number of leaf nodes traversed
    """
    global _cluster_counter, _cluster_list, _cluster_table

    if node is None:
        return 0

    # Try to collect clusters that meet the volume constraint
    try:
        if node.vol_cbm_branch is not None:
            # Check cluster 0
            if node.vol_cbm_branch[0] <= node.volume_constraint:
                _cluster_counter += 1
                _cluster_list.append(_cluster_counter)
                _cluster_table.append(node.branch[0])

            # Check cluster 1
            if node.vol_cbm_branch[1] <= node.volume_constraint:
                _cluster_counter += 1
                _cluster_list.append(_cluster_counter)
                _cluster_table.append(node.branch[1])
    except (AttributeError, IndexError, TypeError):
        pass

    # Check if this is a leaf node
    if node.left is None and node.right is None:
        return 1

    # Recursively traverse left and right subtrees
    return traverse_tree(node.left) + traverse_tree(node.right)


def binary_tree_kmeans_clustering(env, order_ids: List[str],
                                  volume_constraint: float = 2.8) -> List[List[str]]:
    """Perform binary tree K-Means clustering on orders with volume constraints.

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs to cluster
        volume_constraint: Maximum volume in m³ for a cluster (default 2.8)

    Returns:
        List of order clusters, each satisfying the volume constraint
    """
    global _cluster_counter, _cluster_list, _cluster_table

    # Reset global variables
    _cluster_counter = 0
    _cluster_list = []
    _cluster_table = []

    if len(order_ids) == 0:
        return []

    if len(order_ids) == 1:
        return [order_ids]

    # Create the binary tree
    root = BinaryTreeNode(order_ids, env, volume_constraint)

    # Traverse the tree to collect valid clusters
    traverse_tree(root)

    # Return the collected clusters
    return _cluster_table if _cluster_table else [order_ids]


# ============================================================================
# Phase 1: Order-to-Warehouse Allocation
# ============================================================================

@functools.lru_cache(maxsize=10000)
def cached_euclidean_distance(node1_id: int, node1_lat: float, node1_lon: float,
                              node2_id: int, node2_lat: float, node2_lon: float) -> float:
    """Calculate Euclidean distance between two nodes using lat/lon (cached).

    Args:
        node1_id: First node ID
        node1_lat: First node latitude
        node1_lon: First node longitude
        node2_id: Second node ID
        node2_lat: Second node latitude
        node2_lon: Second node longitude

    Returns:
        Euclidean distance
    """
    return math.sqrt((node2_lat - node1_lat) ** 2 + (node2_lon - node1_lon) ** 2)


def calculate_euclidean_distance(node1, node2) -> float:
    """Calculate Euclidean distance between two nodes using lat/lon.

    Args:
        node1: First node with lat/lon attributes
        node2: Second node with lat/lon attributes

    Returns:
        Euclidean distance
    """
    return cached_euclidean_distance(node1.id, node1.lat, node1.lon,
                                     node2.id, node2.lat, node2.lon)


def allocate_orders_to_warehouses(env, adjacency_list: Optional[Dict] = None, use_road_distance: bool = True) -> Dict[str, str]:
    """Allocate each order to the most suitable warehouse.

    Prefers warehouses that:
    1. Have all required SKUs in stock
    2. Are closest to the order destination (using road network distance if available)

    Args:
        env: LogisticsEnvironment instance
        adjacency_list: Road network adjacency list (optional)
        use_road_distance: Whether to use road network distance (default True)

    Returns:
        Dict mapping order_id to warehouse_id
    """
    order_allocations = {}

    # Cache for distance calculations
    distance_cache = {}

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

            # Calculate distance from warehouse to order destination
            cache_key = (warehouse.location.id, order.destination.id)

            if cache_key not in distance_cache:
                if use_road_distance and adjacency_list:
                    # Try to use road network distance
                    path = dijkstra_shortest_path(env, adjacency_list,
                                                warehouse.location.id,
                                                order.destination.id)
                    if path:
                        distance_cache[cache_key] = env.get_route_distance(path)
                    else:
                        # Fallback to Euclidean if no path found
                        warehouse_node = env.nodes[warehouse.location.id]
                        order_node = env.nodes[order.destination.id]
                        distance_cache[cache_key] = calculate_euclidean_distance(warehouse_node, order_node)
                else:
                    # Use Euclidean distance
                    warehouse_node = env.nodes[warehouse.location.id]
                    order_node = env.nodes[order.destination.id]
                    distance_cache[cache_key] = calculate_euclidean_distance(warehouse_node, order_node)

            distance = distance_cache[cache_key]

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
                    cache_key = (warehouse.location.id, order.destination.id)

                    if cache_key not in distance_cache:
                        if use_road_distance and adjacency_list:
                            path = dijkstra_shortest_path(env, adjacency_list,
                                                        warehouse.location.id,
                                                        order.destination.id)
                            if path:
                                distance_cache[cache_key] = env.get_route_distance(path)
                            else:
                                warehouse_node = env.nodes[warehouse.location.id]
                                order_node = env.nodes[order.destination.id]
                                distance_cache[cache_key] = calculate_euclidean_distance(warehouse_node, order_node)
                        else:
                            warehouse_node = env.nodes[warehouse.location.id]
                            order_node = env.nodes[order.destination.id]
                            distance_cache[cache_key] = calculate_euclidean_distance(warehouse_node, order_node)

                    distance = distance_cache[cache_key]

                    if distance < best_score:
                        best_score = distance
                        best_warehouse = warehouse_id

        if best_warehouse:
            order_allocations[order_id] = best_warehouse

    return order_allocations


# ============================================================================
# Phase 2: Cluster Orders by Warehouse
# ============================================================================


def get_optimal_volume_constraint(env, warehouse_id: str) -> float:
    """Calculate optimal volume constraint based on available vehicles.

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID

    Returns:
        Optimal volume constraint in m³
    """
    warehouse = env.warehouses[warehouse_id]
    if not warehouse.vehicles:
        return 2.8  # fallback to default

    # Use 80% of median vehicle capacity to allow flexibility
    capacities = [v.capacity_volume for v in warehouse.vehicles]
    median_capacity = sorted(capacities)[len(capacities) // 2]
    return median_capacity * 0.8


def cluster_orders_by_warehouse_with_binary_tree(env, order_allocations: Dict[str, str],
                                                 volume_constraint: Optional[float] = None) -> Dict[str, List[List[str]]]:
    """Group orders by warehouse and apply binary tree K-Means clustering.

    This function implements the optimization technique from improvement.md:
    - First groups orders by warehouse
    - Then applies binary tree K-Means clustering to each warehouse's orders
    - Ensures each cluster satisfies the volume constraint

    Args:
        env: LogisticsEnvironment instance
        order_allocations: Dict mapping order_id to warehouse_id
        volume_constraint: Maximum volume in m³ for a cluster (if None, calculated dynamically)

    Returns:
        Dict mapping warehouse_id to list of order clusters
    """
    warehouse_order_clusters = defaultdict(list)

    # First, group orders by warehouse
    warehouse_orders = defaultdict(list)
    for order_id, warehouse_id in order_allocations.items():
        warehouse_orders[warehouse_id].append(order_id)

    # Apply binary tree K-Means clustering to each warehouse's orders
    for warehouse_id, order_ids in warehouse_orders.items():
        if len(order_ids) == 0:
            continue

        # Calculate optimal volume constraint for this warehouse if not provided
        constraint = volume_constraint if volume_constraint is not None else get_optimal_volume_constraint(env, warehouse_id)

        # Apply binary tree K-Means clustering with volume constraints
        clusters = binary_tree_kmeans_clustering(env, order_ids, constraint)
        warehouse_order_clusters[warehouse_id] = clusters

    return dict(warehouse_order_clusters)


# ============================================================================
# Phase 3: Route Construction
# ============================================================================

def build_multi_warehouse_pickup_plan(env, order_ids: List[str], home_warehouse_id: str,
                                      available_inventory: Optional[Dict[str, Dict[str, int]]] = None) -> Optional[Dict[str, Dict[str, int]]]:
    """Build a pickup plan that can source items from multiple warehouses.

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs to fulfill
        home_warehouse_id: Home warehouse ID for the vehicle
        available_inventory: Optional dict tracking available inventory per warehouse

    Returns:
        Dict mapping warehouse_id to {sku_id: quantity} or None if cannot fulfill
    """
    # Collect all required items
    required_items = defaultdict(int)
    for order_id in order_ids:
        order = env.orders[order_id]
        for sku_id, quantity in order.requested_items.items():
            required_items[sku_id] += quantity

    # Plan pickups from warehouses
    pickup_plan = {}  # {warehouse_id: {sku_id: quantity}}

    for sku_id, needed_qty in required_items.items():
        remaining = needed_qty

        # Find warehouses with this SKU, prioritize home warehouse
        warehouses_with_sku = []

        for wh_id, wh in env.warehouses.items():
            inventory_to_check = available_inventory[wh_id] if available_inventory else wh.inventory
            available = inventory_to_check.get(sku_id, 0)
            if available > 0:
                # Prioritize home warehouse
                priority = 0 if wh_id == home_warehouse_id else 1
                warehouses_with_sku.append((priority, wh_id, available))

        # Sort by priority (home warehouse first)
        warehouses_with_sku.sort()

        # Allocate from warehouses
        for priority, wh_id, available in warehouses_with_sku:
            if remaining <= 0:
                break
            take = min(remaining, available)
            if wh_id not in pickup_plan:
                pickup_plan[wh_id] = {}
            pickup_plan[wh_id][sku_id] = pickup_plan[wh_id].get(sku_id, 0) + take
            remaining -= take

        # Check if we could fulfill this SKU
        if remaining > 0:
            # Cannot fulfill all orders
            return None

    return pickup_plan


def build_route_for_orders(env, vehicle_id: str, order_ids: List[str], warehouse_id: str,
                           adjacency_list: Dict, available_inventory: Optional[Dict[str, Dict[str, int]]] = None) -> Optional[Dict]:
    """Build a route for a vehicle to deliver a set of orders.

    Uses nearest-neighbor heuristic to order deliveries.

    Args:
        env: LogisticsEnvironment instance
        vehicle_id: Vehicle ID
        order_ids: List of order IDs to deliver
        warehouse_id: Home warehouse ID
        adjacency_list: Road network adjacency list
        available_inventory: Optional dict tracking available inventory per warehouse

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

    # Check if warehouse has all required items (use tracked inventory if provided)
    inventory_to_check = available_inventory[warehouse_id] if available_inventory else warehouse.inventory
    for sku_id, quantity in items_to_pickup.items():
        if inventory_to_check.get(sku_id, 0) < quantity:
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

        # Find path between start and end using Dijkstra's algorithm
        path = dijkstra_shortest_path(env, adjacency_list, start_node, end_node)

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


def build_multi_warehouse_route(env, vehicle_id: str, order_ids: List[str], home_warehouse_id: str,
                                adjacency_list: Dict, available_inventory: Optional[Dict[str, Dict[str, int]]] = None) -> Optional[Dict]:
    """Build a route that can pick up from multiple warehouses.

    Args:
        env: LogisticsEnvironment instance
        vehicle_id: Vehicle ID
        order_ids: List of order IDs to deliver
        home_warehouse_id: Home warehouse ID
        adjacency_list: Road network adjacency list
        available_inventory: Optional dict tracking available inventory per warehouse

    Returns:
        Route dict with vehicle_id and steps, or None if route cannot be built
    """
    if not order_ids:
        return None

    vehicle = env.get_vehicle_by_id(vehicle_id)
    home_warehouse = env.warehouses[home_warehouse_id]
    home_warehouse_node = home_warehouse.location.id

    # Calculate total weight and volume needed
    total_weight = 0.0
    total_volume = 0.0

    for order_id in order_ids:
        order_weight, order_volume = calculate_order_weight_volume(env, order_id)
        total_weight += order_weight
        total_volume += order_volume

    # Check if vehicle can handle the load
    if total_weight > vehicle.capacity_weight or total_volume > vehicle.capacity_volume:
        return None

    # Build multi-warehouse pickup plan
    pickup_plan = build_multi_warehouse_pickup_plan(env, order_ids, home_warehouse_id, available_inventory)
    if not pickup_plan:
        return None

    # Build route: home → warehouse pickups → deliveries → home
    steps = []
    route_nodes = [home_warehouse_node]  # Start at home warehouse

    # Add pickup warehouses (excluding home warehouse, we'll handle it first)
    pickup_warehouses = [wh_id for wh_id in pickup_plan.keys() if wh_id != home_warehouse_id]

    # Add pickup warehouse nodes
    for wh_id in pickup_warehouses:
        warehouse = env.warehouses[wh_id]
        route_nodes.append(warehouse.location.id)

    # Determine delivery sequence using nearest-neighbor from last pickup location
    delivery_sequence = []
    remaining_orders = order_ids.copy()
    current_node_id = route_nodes[-1] if len(route_nodes) > 1 else home_warehouse_node

    while remaining_orders:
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
            return None

        delivery_sequence.append(nearest_order)
        remaining_orders.remove(nearest_order)
        current_node_id = env.orders[nearest_order].destination.id

    # Add delivery destinations
    for order_id in delivery_sequence:
        order = env.orders[order_id]
        route_nodes.append(order.destination.id)

    # Return to home warehouse
    route_nodes.append(home_warehouse_node)

    # Build steps with pathfinding between consecutive nodes
    pickup_index = 0
    delivery_index = 0

    for i in range(len(route_nodes) - 1):
        start_node = route_nodes[i]
        end_node = route_nodes[i + 1]

        # Find path between start and end
        path = dijkstra_shortest_path(env, adjacency_list, start_node, end_node)
        if path is None:
            return None

        # Add steps for this segment
        for j, node_id in enumerate(path):
            pickups = []
            deliveries = []
            unloads = []

            # Pickup at home warehouse (first node)
            if i == 0 and j == 0 and home_warehouse_id in pickup_plan:
                pickups = [
                    {'warehouse_id': home_warehouse_id, 'sku_id': sku_id, 'quantity': quantity}
                    for sku_id, quantity in pickup_plan[home_warehouse_id].items()
                ]

            # Pickup at other warehouses
            if node_id == end_node and pickup_index < len(pickup_warehouses):
                wh_id = pickup_warehouses[pickup_index]
                warehouse = env.warehouses[wh_id]
                if node_id == warehouse.location.id and wh_id in pickup_plan:
                    pickups = [
                        {'warehouse_id': wh_id, 'sku_id': sku_id, 'quantity': quantity}
                        for sku_id, quantity in pickup_plan[wh_id].items()
                    ]
                    pickup_index += 1

            # Delivery at order destination
            if node_id == end_node and delivery_index < len(delivery_sequence):
                order_id = delivery_sequence[delivery_index]
                order = env.orders[order_id]
                if node_id == order.destination.id:
                    deliveries = [
                        {'order_id': order_id, 'sku_id': sku_id, 'quantity': quantity}
                        for sku_id, quantity in order.requested_items.items()
                    ]
                    delivery_index += 1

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
    route_nodes_for_distance = [step['node_id'] for step in steps]
    total_distance = env.get_route_distance(route_nodes_for_distance)

    # Check if route exceeds vehicle's max distance
    if total_distance and vehicle.max_distance and total_distance > vehicle.max_distance:
        if len(order_ids) > 1:
            return None

    return {
        'vehicle_id': vehicle_id,
        'steps': steps
    }


def select_best_vehicle(env, warehouse_id: str, required_weight: float,
                       required_volume: float, used_vehicles: set) -> Optional[str]:
    """Select most efficient vehicle for the load using bin packing strategy.

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        required_weight: Required weight capacity in kg
        required_volume: Required volume capacity in m³
        used_vehicles: Set of already used vehicle IDs

    Returns:
        Vehicle ID or None if no suitable vehicle found
    """
    warehouse = env.warehouses[warehouse_id]

    # Find vehicles that can handle the load
    suitable_vehicles = []
    for vehicle in warehouse.vehicles:
        if (vehicle.id not in used_vehicles and
            vehicle.capacity_weight >= required_weight and
            vehicle.capacity_volume >= required_volume):
            # Calculate utilization score (higher is better)
            utilization = (required_weight / vehicle.capacity_weight +
                          required_volume / vehicle.capacity_volume) / 2
            suitable_vehicles.append((vehicle.id, utilization, vehicle.fixed_cost))

    if not suitable_vehicles:
        return None

    # Sort by: high utilization, then low fixed cost
    suitable_vehicles.sort(key=lambda x: (-x[1], x[2]))
    return suitable_vehicles[0][0]


def assign_vehicles_to_orders(env, warehouse_id: str, order_ids: List[str],
                              adjacency_list: Dict, available_inventory: Optional[Dict[str, Dict[str, int]]] = None) -> List[Dict]:
    """Assign vehicles from a warehouse to deliver orders with inventory tracking.

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        order_ids: List of order IDs to deliver
        adjacency_list: Road network adjacency list
        available_inventory: Optional dict tracking available inventory per warehouse

    Returns:
        List of route dicts
    """
    routes = []
    warehouse = env.warehouses[warehouse_id]
    used_vehicles = set()
    remaining_orders = order_ids.copy()

    while remaining_orders:
        # Try to assign as many orders as possible to next best vehicle
        vehicle_orders = []
        total_weight = 0.0
        total_volume = 0.0

        for order_id in remaining_orders[:]:
            # Calculate order requirements
            w, v = calculate_order_weight_volume(env, order_id)

            # Try adding this order to the batch
            test_weight = total_weight + w
            test_volume = total_volume + v

            # Check if we can find a vehicle for this batch
            test_vehicle = select_best_vehicle(env, warehouse_id, test_weight, test_volume, used_vehicles)
            if test_vehicle:
                vehicle_orders.append(order_id)
                total_weight = test_weight
                total_volume = test_volume

        if not vehicle_orders:
            # No more vehicles available or no orders can be assigned
            break

        # Select best vehicle for this batch
        vehicle_id = select_best_vehicle(env, warehouse_id, total_weight, total_volume, used_vehicles)
        if not vehicle_id:
            break

        # Try to build single-warehouse route first
        route = build_route_for_orders(env, vehicle_id, vehicle_orders,
                                       warehouse_id, adjacency_list, available_inventory)

        # If single-warehouse route fails, try multi-warehouse route
        if not route:
            route = build_multi_warehouse_route(env, vehicle_id, vehicle_orders,
                                               warehouse_id, adjacency_list, available_inventory)

        if route:
            routes.append(route)
            used_vehicles.add(vehicle_id)

            # Reserve inventory if tracking is enabled
            if available_inventory:
                # For multi-warehouse routes, we need to check the pickup plan
                pickup_plan = build_multi_warehouse_pickup_plan(env, vehicle_orders, warehouse_id, available_inventory)
                if pickup_plan:
                    for wh_id, items in pickup_plan.items():
                        for sku_id, quantity in items.items():
                            available_inventory[wh_id][sku_id] -= quantity
                else:
                    # Fallback: assume single warehouse
                    for order_id in vehicle_orders:
                        order = env.orders[order_id]
                        for sku_id, quantity in order.requested_items.items():
                            available_inventory[warehouse_id][sku_id] -= quantity

            # Remove assigned orders from remaining
            for order_id in vehicle_orders:
                if order_id in remaining_orders:
                    remaining_orders.remove(order_id)
        else:
            # Route building failed, mark vehicle as used anyway to avoid infinite loop
            used_vehicles.add(vehicle_id)

    return routes


def binary_tree_cluster_solver(env) -> Dict:
    """Improved cluster-based solver using Binary Tree K-Means Clustering.

    Implements the optimization technique from improvement.md:
    - Phase 1: Allocate each order's SKUs to the most suitable warehouse(s) by distance and stock
    - Phase 2: Apply Binary Tree K-Means clustering with volume constraints (2.8 m³)
    - Phase 3: Route construction with nearest-neighbor heuristic

    The binary tree approach creates tighter, volume-constrained clusters that lead to
    more efficient routes while satisfying vehicle capacity constraints.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps
    """
    print("Starting Binary Tree K-Means cluster solver...")

    # Get road network for pathfinding
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Phase 1: Allocate orders to warehouses using road network distances
    print("Phase 1: Allocating orders to warehouses...")
    order_allocations = allocate_orders_to_warehouses(env, adjacency_list, use_road_distance=True)
    print(f"  Allocated {len(order_allocations)} orders to warehouses")

    # Phase 2: Apply Binary Tree K-Means clustering with dynamic volume constraints
    print("Phase 2: Applying Binary Tree K-Means clustering...")
    warehouse_order_clusters = cluster_orders_by_warehouse_with_binary_tree(
        env, order_allocations, volume_constraint=None  # Use dynamic constraints
    )

    total_clusters = sum(len(clusters) for clusters in warehouse_order_clusters.values())
    print(f"  Created {total_clusters} volume-constrained clusters across {len(warehouse_order_clusters)} warehouses")
    for wh_id, clusters in warehouse_order_clusters.items():
        total_orders = sum(len(cluster) for cluster in clusters)
        print(f"    {wh_id}: {len(clusters)} clusters with {total_orders} orders")

    # Phase 3: Build routes with inventory tracking
    print("Phase 3: Building routes with cluster-aware assignment and inventory tracking...")

    # Create a copy of warehouse inventories for tracking
    available_inventory = {
        wh_id: wh.inventory.copy()
        for wh_id, wh in env.warehouses.items()
    }

    all_routes = []

    for warehouse_id, order_clusters in warehouse_order_clusters.items():
        print(f"  Building routes for {warehouse_id} with {len(order_clusters)} clusters...")

        # Flatten all clusters into a single list while preserving cluster information
        # This allows vehicle assignment to pack orders efficiently while respecting spatial clustering
        all_orders = []
        for cluster in order_clusters:
            all_orders.extend(cluster)

        print(f"    Total orders: {len(all_orders)}")

        # Assign vehicles to all orders with inventory tracking
        routes = assign_vehicles_to_orders(env, warehouse_id, all_orders, adjacency_list, available_inventory)
        all_routes.extend(routes)
        print(f"    Created {len(routes)} routes")

    solution = {"routes": all_routes}
    print(f"Binary Tree K-Means cluster solver complete: {len(all_routes)} total routes")

    return solution


def my_solver(env) -> Dict:
    """Main solver function - uses binary_tree_cluster_solver implementation.

    This solver implements the Binary Tree K-Means Clustering optimization
    technique from improvement.md for better route planning with volume constraints.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps
    """
    solution = binary_tree_cluster_solver(env)

    return solution


# Alias for backward compatibility with test files
solver = my_solver


if __name__ == '__main__':
    env = LogisticsEnvironment()
    solution = my_solver(env)
    print(f"\nSolution generated with {len(solution['routes'])} routes")
