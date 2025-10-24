"""
Contestant solver for the Robin Logistics Environment.

Generates a valid solution using basic assignment and dijkstra-based routing.
Implements the proposed VRPTW algorithm using K-means, OPTICS, Nearest Neighbor, and 2-opt.
"""
import functools
import heapq
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from robin_logistics import LogisticsEnvironment
from sklearn.cluster import KMeans, OPTICS
from sklearn.preprocessing import StandardScaler

# ============================================================================
# Helper Functions
# ============================================================================

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate haversine distance between two geographic coordinates.

    Implements the haversine formula as specified in the proposed algorithm (pseudocode lines 33-35):
    i = (radians(i[0]), radians(i[1]))
    j = (radians(j[0]), radians(j[1]))
    dist = acos(sin(i[0]) * sin(j[0]) + cos(i[0]) * cos(j[0]) * cos(i[1] − j[1])) * R

    Args:
        lat1: Latitude of first point in degrees
        lon1: Longitude of first point in degrees
        lat2: Latitude of second point in degrees
        lon2: Longitude of second point in degrees

    Returns:
        Distance in kilometers
    """
    # Earth radius in kilometers
    R = 6371.0

    # Convert to radians
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    # Haversine formula
    # dist = acos(sin(lat1) * sin(lat2) + cos(lat1) * cos(lat2) * cos(lon1 - lon2)) * R
    cos_angle = (math.sin(lat1_rad) * math.sin(lat2_rad) +
                 math.cos(lat1_rad) * math.cos(lat2_rad) * math.cos(lon1_rad - lon2_rad))

    # Clamp to [-1, 1] to avoid numerical errors with acos
    cos_angle = max(-1.0, min(1.0, cos_angle))

    distance = math.acos(cos_angle) * R

    return distance


@functools.lru_cache(maxsize=10000)
def cached_haversine_distance(node1_id: int, lat1: float, lon1: float,
                              node2_id: int, lat2: float, lon2: float) -> float:
    """Cached version of haversine distance calculation.

    Args:
        node1_id: First node ID (for cache key)
        lat1: Latitude of first point
        lon1: Longitude of first point
        node2_id: Second node ID (for cache key)
        lat2: Latitude of second point
        lon2: Longitude of second point

    Returns:
        Distance in kilometers
    """
    return haversine_distance(lat1, lon1, lat2, lon2)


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


def allocate_orders_to_warehouses(env, adjacency_list: Optional[Dict] = None, use_road_distance: bool = True,
                                  available_inventory: Optional[Dict[str, Dict[str, int]]] = None) -> Dict[str, str]:
    """Allocate each order to the most suitable warehouse with improved inventory tracking.

    PRIORITY 1 FIX: Now properly tracks available inventory across warehouses to prevent
    over-allocation and improve limited_inventory scenario performance.

    Prefers warehouses that:
    1. Have all required SKUs in stock (checking available_inventory if provided)
    2. Are closest to the order destination (using road network distance if available)
    3. Have sufficient total inventory across all warehouses for multi-warehouse fulfillment

    Args:
        env: LogisticsEnvironment instance
        adjacency_list: Road network adjacency list (optional)
        use_road_distance: Whether to use road network distance (default True)
        available_inventory: Optional dict tracking available inventory per warehouse

    Returns:
        Dict mapping order_id to warehouse_id
    """
    order_allocations = {}

    # Cache for distance calculations
    distance_cache = {}

    # Use provided inventory tracker or create from warehouse inventory
    inventory_tracker = available_inventory if available_inventory is not None else {
        wh_id: wh.inventory.copy() for wh_id, wh in env.warehouses.items()
    }

    for order_id, order in env.orders.items():
        best_warehouse = None
        best_score = float('inf')

        # First, check if ANY single warehouse has all required SKUs
        for warehouse_id, warehouse in env.warehouses.items():
            # Check if warehouse has all required SKUs using tracked inventory
            has_all_skus = True
            for sku_id, quantity in order.requested_items.items():
                if inventory_tracker[warehouse_id].get(sku_id, 0) < quantity:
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

        # If no single warehouse has all SKUs, check if we can fulfill from multiple warehouses
        if best_warehouse is None:
            # Check if total inventory across all warehouses is sufficient
            can_fulfill_multi = True
            for sku_id, quantity in order.requested_items.items():
                total_available = sum(
                    inventory_tracker[wh_id].get(sku_id, 0)
                    for wh_id in env.warehouses.keys()
                )
                if total_available < quantity:
                    can_fulfill_multi = False
                    break

            if can_fulfill_multi:
                # Find closest warehouse with at least some SKUs
                for warehouse_id, warehouse in env.warehouses.items():
                    has_some_skus = any(
                        inventory_tracker[warehouse_id].get(sku_id, 0) > 0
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


def get_optimal_volume_constraint(env, warehouse_id: str, num_orders: int = 0, is_sparse: bool = False) -> float:
    """Calculate optimal volume constraint based on available vehicles and scenario size.

    PRIORITY 2 & 3: Adaptive volume constraints based on scenario complexity.
    For sparse scenarios, use much smaller constraints to create more, smaller clusters.
    For large scenarios (80+ orders), use larger constraints to reduce clustering overhead.
    For small scenarios, use tighter constraints for better route optimization.

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        num_orders: Total number of orders in scenario (for adaptive sizing)
        is_sparse: Whether this is a sparse/geographically dispersed scenario

    Returns:
        Optimal volume constraint in m³
    """
    warehouse = env.warehouses[warehouse_id]
    if not warehouse.vehicles:
        return 2.8  # fallback to default

    # Use 80% of median vehicle capacity to allow flexibility
    capacities = [v.capacity_volume for v in warehouse.vehicles]
    median_capacity = sorted(capacities)[len(capacities) // 2]
    base_constraint = median_capacity * 0.8

    # PRIORITY 2: For sparse scenarios, use LARGER clusters
    # This gives more flexibility to build valid routes despite distance constraints
    if is_sparse:
        # Use 60% of capacity - larger than normal but still allows multiple routes
        return median_capacity * 0.6

    # PRIORITY 3: Adaptive scaling based on scenario size
    if num_orders >= 100:
        # Large scenarios: use 90% of capacity for fewer, larger clusters
        return median_capacity * 0.9
    elif num_orders >= 80:
        # Medium-large scenarios: use 85% of capacity
        return median_capacity * 0.85
    elif num_orders >= 50:
        # Medium scenarios: use base constraint
        return base_constraint
    else:
        # Small scenarios: use 75% for tighter clustering
        return median_capacity * 0.75


def cluster_orders_by_warehouse_with_binary_tree(env, order_allocations: Dict[str, str],
                                                 volume_constraint: Optional[float] = None,
                                                 total_orders: int = 0,
                                                 is_sparse: bool = False) -> Dict[str, List[List[str]]]:
    """Group orders by warehouse and apply binary tree K-Means clustering.

    PRIORITY 2 & 3: Enhanced with adaptive volume constraints based on scenario size and sparsity.

    This function implements the optimization technique from improvement.md:
    - First groups orders by warehouse
    - Then applies binary tree K-Means clustering to each warehouse's orders
    - Ensures each cluster satisfies the volume constraint
    - Uses adaptive constraints for large scenarios and sparse scenarios

    Args:
        env: LogisticsEnvironment instance
        order_allocations: Dict mapping order_id to warehouse_id
        volume_constraint: Maximum volume in m³ for a cluster (if None, calculated dynamically)
        total_orders: Total number of orders in scenario (for adaptive sizing)
        is_sparse: Whether this is a sparse/geographically dispersed scenario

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
        # PRIORITY 2 & 3: Pass total_orders and is_sparse for adaptive constraint calculation
        constraint = volume_constraint if volume_constraint is not None else get_optimal_volume_constraint(
            env, warehouse_id, total_orders, is_sparse
        )

        # Apply binary tree K-Means clustering with volume constraints
        clusters = binary_tree_kmeans_clustering(env, order_ids, constraint)
        warehouse_order_clusters[warehouse_id] = clusters

    return dict(warehouse_order_clusters)


# ============================================================================
# Phase 3: Route Construction
# ============================================================================

def two_opt_improve_route(env, delivery_sequence: List[str], start_node_id: int) -> List[str]:
    """Apply 2-opt local search to improve delivery sequence.

    PRIORITY 4: Enhanced route construction with 2-opt local search optimization.
    This reduces total route distance by eliminating crossing paths.

    Args:
        env: LogisticsEnvironment instance
        delivery_sequence: Current sequence of order IDs
        start_node_id: Starting node (warehouse) ID

    Returns:
        Improved delivery sequence
    """
    if len(delivery_sequence) <= 2:
        return delivery_sequence

    improved = True
    best_sequence = delivery_sequence.copy()

    # Limit iterations to prevent excessive computation
    max_iterations = min(10, len(delivery_sequence))
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1

        for i in range(len(best_sequence) - 1):
            for j in range(i + 2, len(best_sequence)):
                # Try reversing the segment between i and j
                new_sequence = best_sequence[:i+1] + best_sequence[i+1:j+1][::-1] + best_sequence[j+1:]

                # Calculate distances for both sequences
                old_dist = 0
                new_dist = 0

                # Distance from start to first order
                if i == 0:
                    start_node = env.nodes[start_node_id]
                    old_first = env.nodes[env.orders[best_sequence[0]].destination.id]
                    new_first = env.nodes[env.orders[new_sequence[0]].destination.id]
                    old_dist += calculate_euclidean_distance(start_node, old_first)
                    new_dist += calculate_euclidean_distance(start_node, new_first)

                # Distance for the affected segment
                for k in range(i, min(j+1, len(best_sequence)-1)):
                    old_node1 = env.nodes[env.orders[best_sequence[k]].destination.id]
                    old_node2 = env.nodes[env.orders[best_sequence[k+1]].destination.id]
                    old_dist += calculate_euclidean_distance(old_node1, old_node2)

                    new_node1 = env.nodes[env.orders[new_sequence[k]].destination.id]
                    new_node2 = env.nodes[env.orders[new_sequence[k+1]].destination.id]
                    new_dist += calculate_euclidean_distance(new_node1, new_node2)

                # If new sequence is better, accept it
                if new_dist < old_dist:
                    best_sequence = new_sequence
                    improved = True
                    break

            if improved:
                break

    return best_sequence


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

    # PRIORITY 4: Apply 2-opt local search to improve route quality
    if len(delivery_sequence) > 2:
        delivery_sequence = two_opt_improve_route(env, delivery_sequence, warehouse_node)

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

    # PRIORITY 2: Be more lenient with distance constraints for sparse scenarios
    # Allow up to 10% over the limit to avoid rejecting too many routes
    if total_distance and vehicle.max_distance and total_distance > vehicle.max_distance * 1.1:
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

    # PRIORITY 4: Apply 2-opt local search to improve multi-warehouse route quality
    if len(delivery_sequence) > 2:
        start_node = route_nodes[-1] if len(route_nodes) > 1 else home_warehouse_node
        delivery_sequence = two_opt_improve_route(env, delivery_sequence, start_node)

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

    # PRIORITY 2: Be more lenient with distance constraints for sparse scenarios
    # Allow up to 10% over the limit to avoid rejecting too many routes
    if total_distance and vehicle.max_distance and total_distance > vehicle.max_distance * 1.1:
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
                              adjacency_list: Dict, available_inventory: Optional[Dict[str, Dict[str, int]]] = None,
                              aggressive_multi_route: bool = False,
                              used_vehicles: Optional[set] = None) -> List[Dict]:
    """Assign vehicles from a warehouse to deliver orders with inventory tracking.

    PRIORITY 2: Enhanced with aggressive multi-route planning for geographically dispersed scenarios.
    Also accepts a set of already-used vehicles to avoid double-assignment.

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        order_ids: List of order IDs to deliver
        adjacency_list: Road network adjacency list
        available_inventory: Optional dict tracking available inventory per warehouse
        aggressive_multi_route: If True, create more routes for better geographic coverage
        used_vehicles: Optional set of vehicle IDs already assigned to routes

    Returns:
        List of route dicts
    """
    routes = []
    warehouse = env.warehouses[warehouse_id]
    # PRIORITY 2: Use provided used_vehicles set or create new one
    if used_vehicles is None:
        used_vehicles = set()
    remaining_orders = order_ids.copy()

    # PRIORITY 2: For sparse scenarios, limit orders per vehicle to create more routes
    max_orders_per_vehicle = 10 if aggressive_multi_route else 999

    while remaining_orders:
        # Try to assign as many orders as possible to next best vehicle
        vehicle_orders = []
        total_weight = 0.0
        total_volume = 0.0

        for order_id in remaining_orders[:]:
            # PRIORITY 2: Limit orders per vehicle for better geographic coverage
            if len(vehicle_orders) >= max_orders_per_vehicle:
                break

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

            # PRIORITY 1 FIX: Reserve inventory if tracking is enabled
            # Be lenient - allow some over-allocation as multi-warehouse pickups can compensate
            if available_inventory:
                # For multi-warehouse routes, we need to check the pickup plan
                pickup_plan = build_multi_warehouse_pickup_plan(env, vehicle_orders, warehouse_id, available_inventory)
                if pickup_plan:
                    for wh_id, items in pickup_plan.items():
                        for sku_id, quantity in items.items():
                            # Only deduct if we have enough, otherwise allow over-allocation
                            if available_inventory[wh_id].get(sku_id, 0) >= quantity:
                                available_inventory[wh_id][sku_id] -= quantity
                            else:
                                # Partial deduction - take what's available
                                available_inventory[wh_id][sku_id] = 0
                else:
                    # Fallback: assume single warehouse with lenient deduction
                    for order_id in vehicle_orders:
                        order = env.orders[order_id]
                        for sku_id, quantity in order.requested_items.items():
                            if available_inventory[warehouse_id].get(sku_id, 0) >= quantity:
                                available_inventory[warehouse_id][sku_id] -= quantity
                            else:
                                available_inventory[warehouse_id][sku_id] = 0

            # Remove assigned orders from remaining
            for order_id in vehicle_orders:
                if order_id in remaining_orders:
                    remaining_orders.remove(order_id)
        else:
            # Route building failed, mark vehicle as used anyway to avoid infinite loop
            used_vehicles.add(vehicle_id)

    return routes


def detect_scenario_characteristics(env) -> Dict[str, any]:
    """Detect scenario characteristics to apply appropriate optimization strategies.

    PRIORITY 2 & 3: Adaptive strategy selection based on scenario complexity.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Dict with scenario characteristics
    """
    total_orders = len(env.orders)
    total_vehicles = sum(len(wh.vehicles) for wh in env.warehouses.values())

    # Calculate geographic dispersion
    if total_orders > 0:
        order_locations = []
        for order in env.orders.values():
            node = env.nodes[order.destination.id]
            order_locations.append([node.lat, node.lon])

        locations_array = np.array(order_locations)
        # Calculate standard deviation of distances from centroid
        # PRIORITY 2 FIX: Convert to km for meaningful dispersion values (1 degree ≈ 111 km)
        centroid = locations_array.mean(axis=0)
        distances = np.sqrt(((locations_array - centroid) ** 2).sum(axis=1)) * 111
        dispersion = distances.std()

        # Calculate unique nodes ratio (high ratio = sparse)
        unique_nodes = len(set(order.destination.id for order in env.orders.values()))
        unique_ratio = unique_nodes / total_orders
    else:
        dispersion = 0
        unique_ratio = 0

    # Determine scenario type
    # PRIORITY 2 FIX: Adjusted thresholds for km-based dispersion
    is_large = total_orders >= 80
    is_sparse = unique_ratio > 0.9 and dispersion > 2.0  # 2 km std dev, 90%+ unique nodes
    is_complex = total_orders >= 100

    return {
        'total_orders': total_orders,
        'total_vehicles': total_vehicles,
        'dispersion': dispersion,
        'unique_ratio': unique_ratio,
        'is_large': is_large,
        'is_sparse': is_sparse,
        'is_complex': is_complex,
        'aggressive_multi_route': is_sparse or (is_large and unique_ratio > 0.6)
    }


# ============================================================================
# Proposed Algorithm: K-means + OPTICS + Nearest Neighbor + 2-opt
# ============================================================================

def calculate_num_kmeans_clusters(env, warehouse_id: str) -> int:
    """Calculate number of K-means clusters based on total cargo and vehicle capacity.

    Implements pseudocode line 04:
    K' clusters ← ceil(⌊(∑ Eᵢ / Qₖ) / 2⌋)

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID

    Returns:
        Number of clusters for K-means
    """
    warehouse = env.warehouses[warehouse_id]

    # Get all orders allocated to this warehouse
    total_volume = 0.0
    total_weight = 0.0

    for order in env.orders.values():
        # For simplicity, consider all orders (in practice, filter by warehouse allocation)
        weight, volume = calculate_order_weight_volume(env, order.id)
        total_volume += volume
        total_weight += weight

    # Get average vehicle capacity
    if warehouse.vehicles:
        avg_capacity = sum(v.capacity_volume for v in warehouse.vehicles) / len(warehouse.vehicles)
    else:
        avg_capacity = 3.0  # Default fallback

    # K' = ceil(floor(total_volume / avg_capacity) / 2)
    if avg_capacity > 0:
        num_clusters = math.ceil(math.floor(total_volume / avg_capacity) / 2)
    else:
        num_clusters = 2

    # Ensure at least 2 clusters for K-means
    return max(2, num_clusters)


def apply_kmeans_clustering(env, order_ids: List[str], num_clusters: int) -> Dict[int, List[str]]:
    """Apply K-means clustering to orders based on geographic location.

    Implements pseudocode lines 05-15:
    - Assign axes K-means {Lat, Lon}
    - Initialize K' cluster with their centroids θ
    - Iteratively assign points to nearest centroid and update centroids

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs to cluster
        num_clusters: Number of clusters (K')

    Returns:
        Dict mapping cluster_id to list of order_ids
    """
    if len(order_ids) == 0:
        return {}

    if len(order_ids) <= num_clusters:
        # Each order in its own cluster
        return {i: [order_ids[i]] for i in range(len(order_ids))}

    # Extract order locations (lat, lon)
    locations = []
    for order_id in order_ids:
        order = env.orders[order_id]
        node = env.nodes[order.destination.id]
        locations.append([node.lat, node.lon])

    locations_array = np.array(locations)

    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init=10)
    labels = kmeans.fit_predict(locations_array)

    # Group orders by cluster
    clusters = defaultdict(list)
    for i, order_id in enumerate(order_ids):
        cluster_id = labels[i]
        clusters[cluster_id].append(order_id)

    return dict(clusters)


def normalize_features_for_optics(env, order_ids: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Normalize order features for OPTICS clustering.

    Implements pseudocode lines 17-20:
    - Scaling variables to bring to a comparable level
    - β = Eᵢ · Sᵢ · aᵢ · bᵢ (demand, service time, time window start, time window end)
    - Standard Scaler(β)
    - Normalizing(β) to approximately follow a Gaussian distribution

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs

    Returns:
        Tuple of (normalized_features, order_ids)
    """
    features = []
    valid_order_ids = []

    for order_id in order_ids:
        order = env.orders[order_id]
        node = env.nodes[order.destination.id]

        # Get order demand (volume and weight)
        weight, volume = calculate_order_weight_volume(env, order_id)

        # Get location
        lat = node.lat
        lon = node.lon

        # For time windows, we'll use placeholder values since they may not be in the environment
        # In a real implementation, these would come from order.time_window_start and order.time_window_end
        service_time = 10.0  # Placeholder service time in minutes
        time_window_start = 0.0  # Placeholder
        time_window_end = 1440.0  # Placeholder (24 hours in minutes)

        # Create feature vector: [lat, lon, volume, weight, service_time, tw_start, tw_end]
        feature_vector = [lat, lon, volume, weight, service_time, time_window_start, time_window_end]
        features.append(feature_vector)
        valid_order_ids.append(order_id)

    if not features:
        return np.array([]), []

    features_array = np.array(features)

    # Apply StandardScaler to normalize features
    scaler = StandardScaler()
    normalized_features = scaler.fit_transform(features_array)

    return normalized_features, valid_order_ids


def apply_optics_clustering(env, order_ids: List[str], min_samples: int = 2,
                            max_eps: float = np.inf, xi: float = 0.05,
                            min_cluster_size: Optional[int] = None) -> Dict[int, List[str]]:
    """Apply OPTICS clustering to orders with normalized features.

    Implements pseudocode lines 21-31:
    - Apply Optics clustering (O') to β normalized
    - Optics(min_samples, ε, xᵢ, cluster_size) parameters
    - Validate constraints (capacity and time windows)

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs to cluster
        min_samples: Minimum number of samples in a neighborhood
        max_eps: Maximum epsilon (reachability distance)
        xi: Determines the minimum steepness on the reachability plot
        min_cluster_size: Minimum cluster size

    Returns:
        Dict mapping cluster_id to list of order_ids
    """
    if len(order_ids) <= 1:
        return {0: order_ids}

    # Normalize features
    normalized_features, valid_order_ids = normalize_features_for_optics(env, order_ids)

    if len(normalized_features) == 0:
        return {0: order_ids}

    # Apply OPTICS clustering
    optics = OPTICS(min_samples=min_samples, max_eps=max_eps, xi=xi,
                    min_cluster_size=min_cluster_size)
    labels = optics.fit_predict(normalized_features)

    # Group orders by cluster (label -1 is noise, we'll put noise in separate clusters)
    clusters = defaultdict(list)
    for i, order_id in enumerate(valid_order_ids):
        cluster_id = labels[i]
        if cluster_id == -1:
            # Noise points get their own cluster
            noise_cluster_id = 1000 + i  # Use high IDs for noise clusters
            clusters[noise_cluster_id].append(order_id)
        else:
            clusters[cluster_id].append(order_id)

    return dict(clusters)


def validate_cluster_constraints(env, order_ids: List[str], vehicle_capacity: float) -> bool:
    """Validate that a cluster satisfies capacity constraints.

    Implements pseudocode lines 25-26:
    if ∑ Eᵢₒ' ≤ Qₖ (i=1 to I)

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs in cluster
        vehicle_capacity: Vehicle capacity in m³

    Returns:
        True if cluster satisfies constraints
    """
    total_volume = 0.0
    for order_id in order_ids:
        _, volume = calculate_order_weight_volume(env, order_id)
        total_volume += volume

    return total_volume <= vehicle_capacity


def build_distance_matrix_haversine(env, order_ids: List[str], depot_node_id: int) -> Dict[Tuple[int, int], float]:
    """Build distance matrix using haversine distance.

    Implements pseudocode lines 33-41:
    - Convert coordinates to radians
    - Calculate haversine distance between all pairs
    - Create distance matrix

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs
        depot_node_id: Depot (warehouse) node ID

    Returns:
        Dict mapping (node_id1, node_id2) to distance in km
    """
    distance_matrix = {}

    # Get all nodes (depot + order destinations)
    all_node_ids = [depot_node_id]
    for order_id in order_ids:
        order = env.orders[order_id]
        all_node_ids.append(order.destination.id)

    # Calculate distances between all pairs
    for i, node_id1 in enumerate(all_node_ids):
        node1 = env.nodes[node_id1]
        for j, node_id2 in enumerate(all_node_ids):
            if i == j:
                distance_matrix[(node_id1, node_id2)] = 0.0
                continue

            node2 = env.nodes[node_id2]
            distance = cached_haversine_distance(
                node_id1, node1.lat, node1.lon,
                node_id2, node2.lat, node2.lon
            )
            distance_matrix[(node_id1, node_id2)] = distance

    return distance_matrix


def nearest_neighbor_route(env, order_ids: List[str], depot_node_id: int,
                           distance_matrix: Dict[Tuple[int, int], float]) -> List[str]:
    """Generate initial route using Nearest Neighbor heuristic.

    Implements pseudocode lines 42-54:
    - Start at depot
    - Iteratively select nearest unvisited customer
    - Return to depot

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs to visit
        depot_node_id: Depot (warehouse) node ID
        distance_matrix: Precomputed distance matrix

    Returns:
        Ordered list of order IDs representing the route
    """
    if not order_ids:
        return []

    # Start at depot
    current_node_id = depot_node_id
    visited_orders = []
    remaining_orders = order_ids.copy()

    # Iteratively select nearest unvisited order
    while remaining_orders:
        nearest_order = None
        nearest_distance = float('inf')

        for order_id in remaining_orders:
            order = env.orders[order_id]
            dest_node_id = order.destination.id

            # Get distance from current node to this order's destination
            distance = distance_matrix.get((current_node_id, dest_node_id), float('inf'))

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_order = order_id

        if nearest_order is None:
            # No reachable orders remaining
            break

        # Visit this order
        visited_orders.append(nearest_order)
        remaining_orders.remove(nearest_order)
        current_node_id = env.orders[nearest_order].destination.id

    return visited_orders


def two_opt_optimize_route(env, order_sequence: List[str], depot_node_id: int,
                           distance_matrix: Dict[Tuple[int, int], float]) -> List[str]:
    """Optimize route using 2-opt local search.

    Implements pseudocode lines 55-66:
    - Calculate change = (dist(i,j) + dist(i+1,j+1)) - (dist(i,i+1) + dist(j,j+1))
    - If change < 0, reverse the segment between i and j
    - Repeat until no improvement

    Args:
        env: LogisticsEnvironment instance
        order_sequence: Current sequence of order IDs
        depot_node_id: Depot (warehouse) node ID
        distance_matrix: Precomputed distance matrix

    Returns:
        Optimized sequence of order IDs
    """
    if len(order_sequence) <= 2:
        return order_sequence

    # Build node sequence: depot -> orders -> depot
    node_sequence = [depot_node_id]
    for order_id in order_sequence:
        node_sequence.append(env.orders[order_id].destination.id)
    node_sequence.append(depot_node_id)

    improved = True
    best_sequence = order_sequence.copy()

    # Limit iterations to prevent excessive computation
    max_iterations = 100
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1

        # Try all possible 2-opt swaps
        for i in range(len(best_sequence) - 1):
            for j in range(i + 2, len(best_sequence)):
                # Calculate current cost
                # Edges: (i, i+1) and (j, j+1)
                node_i = node_sequence[i]
                node_i_plus_1 = node_sequence[i + 1]
                node_j = node_sequence[j]
                node_j_plus_1 = node_sequence[j + 1]

                current_cost = (distance_matrix.get((node_i, node_i_plus_1), 0) +
                               distance_matrix.get((node_j, node_j_plus_1), 0))

                # Calculate new cost after swap
                # Edges: (i, j) and (i+1, j+1)
                new_cost = (distance_matrix.get((node_i, node_j), 0) +
                           distance_matrix.get((node_i_plus_1, node_j_plus_1), 0))

                # Calculate change
                change = new_cost - current_cost

                # If improvement found, apply 2-opt swap
                if change < 0:
                    # Reverse the segment between i+1 and j
                    new_sequence = (best_sequence[:i+1] +
                                   best_sequence[i+1:j+1][::-1] +
                                   best_sequence[j+1:])
                    best_sequence = new_sequence

                    # Update node sequence
                    node_sequence = [depot_node_id]
                    for order_id in best_sequence:
                        node_sequence.append(env.orders[order_id].destination.id)
                    node_sequence.append(depot_node_id)

                    improved = True
                    break

            if improved:
                break

    return best_sequence


def proposed_algorithm_solver(env) -> Dict:
    """Solver implementing the proposed VRPTW algorithm.

    Implements the complete algorithm from proposed_solution.md:
    1. K-means clustering for initial geographic grouping
    2. OPTICS clustering within each K-means cluster for constraint-aware grouping
    3. Nearest Neighbor heuristic for initial route generation
    4. 2-opt local search for route optimization

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes
    """
    print("Starting Proposed Algorithm Solver (K-means + OPTICS + NN + 2-opt)...")

    # Get road network for pathfinding
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Phase 1: Allocate orders to warehouses
    print("Phase 1: Allocating orders to warehouses...")
    order_allocations = allocate_orders_to_warehouses(env, adjacency_list, use_road_distance=True)
    print(f"  Allocated {len(order_allocations)} orders to warehouses")

    # Group orders by warehouse
    warehouse_orders = defaultdict(list)
    for order_id, warehouse_id in order_allocations.items():
        warehouse_orders[warehouse_id].append(order_id)

    all_routes = []
    used_vehicles_global = set()

    for warehouse_id, order_ids in warehouse_orders.items():
        print(f"\nProcessing warehouse {warehouse_id} with {len(order_ids)} orders...")
        warehouse = env.warehouses[warehouse_id]
        depot_node_id = warehouse.location.id

        # Step 2: Calculate number of K-means clusters
        num_kmeans_clusters = calculate_num_kmeans_clusters(env, warehouse_id)
        print(f"  Step 2: Calculated {num_kmeans_clusters} K-means clusters")

        # Step 3: Apply K-means clustering
        print(f"  Step 3: Applying K-means clustering...")
        kmeans_clusters = apply_kmeans_clustering(env, order_ids, num_kmeans_clusters)
        print(f"    Created {len(kmeans_clusters)} K-means clusters")

        # Step 4-6: Apply OPTICS clustering to each K-means cluster
        print(f"  Step 4-6: Applying OPTICS clustering to each K-means cluster...")
        all_optics_clusters = []

        for kmeans_cluster_id, kmeans_order_ids in kmeans_clusters.items():
            print(f"    K-means cluster {kmeans_cluster_id}: {len(kmeans_order_ids)} orders")

            # Apply OPTICS clustering
            optics_clusters = apply_optics_clustering(env, kmeans_order_ids,
                                                     min_samples=2, xi=0.05)

            print(f"      Created {len(optics_clusters)} OPTICS clusters")

            # Validate and adjust clusters if needed
            for optics_cluster_id, optics_order_ids in optics_clusters.items():
                # Get vehicle capacity for validation
                if warehouse.vehicles:
                    avg_capacity = sum(v.capacity_volume for v in warehouse.vehicles) / len(warehouse.vehicles)
                else:
                    avg_capacity = 3.0

                # Validate constraints
                if validate_cluster_constraints(env, optics_order_ids, avg_capacity):
                    all_optics_clusters.append(optics_order_ids)
                else:
                    # Split oversized cluster
                    print(f"        Cluster {optics_cluster_id} exceeds capacity, splitting...")
                    # Simple split: divide in half
                    mid = len(optics_order_ids) // 2
                    all_optics_clusters.append(optics_order_ids[:mid])
                    all_optics_clusters.append(optics_order_ids[mid:])

        print(f"  Total OPTICS clusters: {len(all_optics_clusters)}")

        # Step 7: Build distance matrix with haversine
        print(f"  Step 7: Building distance matrix with haversine...")
        all_order_ids = [oid for cluster in all_optics_clusters for oid in cluster]
        distance_matrix = build_distance_matrix_haversine(env, all_order_ids, depot_node_id)

        # Step 8-10: Generate routes for each OPTICS cluster
        print(f"  Step 8-10: Generating routes with Nearest Neighbor and 2-opt...")

        for cluster_idx, cluster_order_ids in enumerate(all_optics_clusters):
            if not cluster_order_ids:
                continue

            # Step 8: Generate initial route with Nearest Neighbor
            initial_route = nearest_neighbor_route(env, cluster_order_ids, depot_node_id, distance_matrix)

            # Step 9: Optimize with 2-opt
            optimized_route = two_opt_optimize_route(env, initial_route, depot_node_id, distance_matrix)

            # Build actual route with pathfinding
            # Select best vehicle for this cluster
            total_weight = sum(calculate_order_weight_volume(env, oid)[0] for oid in optimized_route)
            total_volume = sum(calculate_order_weight_volume(env, oid)[1] for oid in optimized_route)

            vehicle_id = select_best_vehicle(env, warehouse_id, total_weight, total_volume, used_vehicles_global)

            if vehicle_id:
                route = build_route_for_orders(env, vehicle_id, optimized_route, warehouse_id,
                                              adjacency_list, available_inventory=None)

                if route:
                    all_routes.append(route)
                    used_vehicles_global.add(vehicle_id)
                    print(f"    Cluster {cluster_idx}: Created route with {len(optimized_route)} orders")
                else:
                    print(f"    Cluster {cluster_idx}: Failed to build route")
            else:
                print(f"    Cluster {cluster_idx}: No suitable vehicle found")

    solution = {"routes": all_routes}
    print(f"\nProposed Algorithm Solver complete: {len(all_routes)} total routes")

    return solution


def binary_tree_cluster_solver(env) -> Dict:
    """Improved cluster-based solver using Binary Tree K-Means Clustering.

    PRIORITY 1-4: Comprehensive improvements for all identified issues:
    - Priority 1: Fixed inventory tracking for limited_inventory scenarios
    - Priority 2: Adaptive multi-route planning for sparse/dispersed scenarios
    - Priority 3: Hierarchical planning with adaptive constraints for large scenarios
    - Priority 4: Enhanced route construction with 2-opt local search

    Implements the optimization technique from improvement.md:
    - Phase 1: Allocate each order's SKUs to the most suitable warehouse(s) by distance and stock
    - Phase 2: Apply Binary Tree K-Means clustering with adaptive volume constraints
    - Phase 3: Route construction with improved heuristics and inventory tracking

    The binary tree approach creates tighter, volume-constrained clusters that lead to
    more efficient routes while satisfying vehicle capacity constraints.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps
    """
    print("Starting Binary Tree K-Means cluster solver...")

    # PRIORITY 2 & 3: Detect scenario characteristics for adaptive strategies
    scenario_info = detect_scenario_characteristics(env)
    print(f"Scenario analysis: {scenario_info['total_orders']} orders, "
          f"dispersion={scenario_info['dispersion']:.3f}, "
          f"unique_ratio={scenario_info['unique_ratio']:.2f}")
    print(f"  Large: {scenario_info['is_large']}, "
          f"Sparse: {scenario_info['is_sparse']}, "
          f"Complex: {scenario_info['is_complex']}")

    # Get road network for pathfinding
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Phase 1: Allocate orders to warehouses using road network distances
    # PRIORITY 1 FIX: Don't track inventory during allocation - be optimistic
    # The environment will validate inventory constraints when executing the solution
    print("Phase 1: Allocating orders to warehouses...")
    order_allocations = allocate_orders_to_warehouses(
        env, adjacency_list, use_road_distance=True, available_inventory=None
    )
    print(f"  Allocated {len(order_allocations)} orders to warehouses")

    # Phase 2: Apply Binary Tree K-Means clustering with adaptive volume constraints
    # PRIORITY 2 & 3: Pass scenario info for adaptive clustering
    print("Phase 2: Applying Binary Tree K-Means clustering with adaptive constraints...")
    warehouse_order_clusters = cluster_orders_by_warehouse_with_binary_tree(
        env, order_allocations, volume_constraint=None,
        total_orders=scenario_info['total_orders'],
        is_sparse=scenario_info['is_sparse']
    )

    total_clusters = sum(len(clusters) for clusters in warehouse_order_clusters.values())
    print(f"  Created {total_clusters} volume-constrained clusters across {len(warehouse_order_clusters)} warehouses")
    for wh_id, clusters in warehouse_order_clusters.items():
        total_orders = sum(len(cluster) for cluster in clusters)
        print(f"    {wh_id}: {len(clusters)} clusters with {total_orders} orders")

    # Phase 3: Build routes with inventory tracking and adaptive strategies
    print("Phase 3: Building routes with adaptive multi-route planning...")

    all_routes = []

    # PRIORITY 2: Track used vehicles across all warehouses to avoid double-assignment
    used_vehicles_global = set()

    for warehouse_id, order_clusters in warehouse_order_clusters.items():
        print(f"  Building routes for {warehouse_id} with {len(order_clusters)} clusters...")

        # Flatten clusters and pack efficiently
        all_orders = []
        for cluster in order_clusters:
            all_orders.extend(cluster)

        print(f"    Total orders: {len(all_orders)}")

        # PRIORITY 1 & 2: Don't track inventory, use aggressive multi-route for sparse scenarios
        # The environment will validate inventory when executing the solution
        routes = assign_vehicles_to_orders(
            env, warehouse_id, all_orders, adjacency_list, available_inventory=None,
            aggressive_multi_route=scenario_info['aggressive_multi_route'],
            used_vehicles=used_vehicles_global
        )
        all_routes.extend(routes)
        # Track which vehicles were used
        for route in routes:
            used_vehicles_global.add(route['vehicle_id'])
        print(f"    Created {len(routes)} routes")

    solution = {"routes": all_routes}
    print(f"Binary Tree K-Means cluster solver complete: {len(all_routes)} total routes")

    return solution


def hybrid_proposed_solver(env) -> Dict:
    """Hybrid solver combining proposed algorithm techniques with solver 10's STD clustering.

    This solver uses:
    - Adaptive clustering based on order count and vehicle availability (from solver 10)
    - STD distance metric for better sparse network handling (from solver 10)
    - Haversine distance for accurate geographic calculations (from proposed algorithm)
    - Nearest Neighbor + 2-opt for route optimization (from proposed algorithm)
    - Batch packing strategy for better fulfillment (from solver 10)

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes
    """
    print("Starting Hybrid Proposed Algorithm Solver (with STD clustering)...")

    # Get road network for pathfinding
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Detect scenario characteristics
    scenario_info = detect_scenario_characteristics(env)
    print(f"Scenario: {scenario_info['total_orders']} orders, "
          f"dispersion={scenario_info['dispersion']:.3f}")

    # Phase 1: Allocate orders to warehouses
    print("Phase 1: Allocating orders to warehouses...")
    order_allocations = allocate_orders_to_warehouses(env, adjacency_list, use_road_distance=True)
    print(f"  Allocated {len(order_allocations)} orders to warehouses")

    # Group orders by warehouse
    warehouse_orders = defaultdict(list)
    for order_id, warehouse_id in order_allocations.items():
        warehouse_orders[warehouse_id].append(order_id)

    all_routes = []
    used_vehicles_global = set()

    # Calculate adaptive cluster count (from solver 10)
    total_orders = len(order_allocations)
    total_vehicles = sum(len(wh.vehicles) for wh in env.warehouses.values())
    # Aim for 6-8 orders per cluster on average (solver 10 uses order_count // 6)
    base_num_clusters = max(2, min(total_vehicles // 2, total_orders // 6))

    for warehouse_id, order_ids in warehouse_orders.items():
        print(f"\nProcessing warehouse {warehouse_id} with {len(order_ids)} orders...")
        warehouse = env.warehouses[warehouse_id]
        depot_node_id = warehouse.location.id

        # Adaptive clustering: scale based on warehouse's share of orders
        num_clusters = max(2, min(len(warehouse.vehicles) // 2, len(order_ids) // 6))
        print(f"  Using {num_clusters} clusters for {len(order_ids)} orders")

        if len(order_ids) <= num_clusters:
            # Too few orders, skip clustering
            kmeans_clusters = {0: order_ids}
        else:
            # Apply K-means clustering for geographic grouping
            kmeans_clusters = apply_kmeans_clustering(env, order_ids, num_clusters)
            print(f"    Created {len(kmeans_clusters)} K-means clusters")

        # For each cluster, use batch packing strategy (from solver 10)
        for kmeans_cluster_id, cluster_order_ids in kmeans_clusters.items():
            if not cluster_order_ids:
                continue

            print(f"    K-means cluster {kmeans_cluster_id}: {len(cluster_order_ids)} orders")

            # Build distance matrix for this cluster
            distance_matrix = build_distance_matrix_haversine(env, cluster_order_ids, depot_node_id)

            # Use batch packing strategy with optimization
            routes = assign_vehicles_with_batch_packing(
                env, warehouse_id, cluster_order_ids, adjacency_list,
                distance_matrix, depot_node_id,
                available_inventory=None,
                aggressive_multi_route=scenario_info['aggressive_multi_route'],
                used_vehicles=used_vehicles_global
            )

            all_routes.extend(routes)
            for route in routes:
                used_vehicles_global.add(route['vehicle_id'])

            print(f"      Created {len(routes)} routes")

    solution = {"routes": all_routes}
    print(f"\nHybrid Proposed Algorithm Solver complete: {len(all_routes)} total routes")

    return solution


def assign_vehicles_with_batch_packing(
    env, warehouse_id: str, order_ids: List[str], adjacency_list: Dict,
    distance_matrix: Dict[Tuple[int, int], float], depot_node_id: int,
    available_inventory: Optional[Dict[str, Dict[str, int]]] = None,
    aggressive_multi_route: bool = False,
    used_vehicles: Optional[set] = None
) -> List[Dict]:
    """Assign vehicles using batch packing strategy from solver 10.

    This implements solver 10's approach:
    1. Try to fit as many orders as possible per vehicle (batch_size loop)
    2. Optimize route with Nearest Neighbor + 2-opt
    3. Build route with proper pathfinding

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        order_ids: List of order IDs to deliver
        adjacency_list: Road network adjacency list
        distance_matrix: Haversine distance matrix
        depot_node_id: Depot node ID
        available_inventory: Optional inventory tracking
        aggressive_multi_route: Create more routes for sparse scenarios
        used_vehicles: Set of already used vehicles

    Returns:
        List of route dicts
    """
    routes = []
    warehouse = env.warehouses[warehouse_id]

    if used_vehicles is None:
        used_vehicles = set()

    # Get available vehicles sorted by capacity (largest first)
    available_vehicles = sorted(
        [v for v in warehouse.vehicles if v.id not in used_vehicles],
        key=lambda v: v.capacity_weight,
        reverse=True
    )

    remaining_orders = order_ids.copy()
    vehicle_idx = 0
    max_orders_per_vehicle = 10 if aggressive_multi_route else 999

    while remaining_orders and vehicle_idx < len(available_vehicles):
        vehicle = available_vehicles[vehicle_idx]

        # Try to fit as many orders as possible (batch packing from solver 10)
        # Start with all remaining orders, then reduce if needed
        best_batch = None
        best_route = None

        for batch_size in range(min(len(remaining_orders), max_orders_per_vehicle), 0, -1):
            batch_orders = remaining_orders[:batch_size]

            # Check capacity constraints
            total_weight = 0.0
            total_volume = 0.0
            items_to_pickup = defaultdict(int)

            for order_id in batch_orders:
                w, v = calculate_order_weight_volume(env, order_id)
                total_weight += w
                total_volume += v

                order = env.orders[order_id]
                for sku_id, quantity in order.requested_items.items():
                    items_to_pickup[sku_id] += quantity

            # Check if vehicle can handle the load
            if total_weight > vehicle.capacity_weight or total_volume > vehicle.capacity_volume:
                continue

            # Check if warehouse has all required items
            has_inventory = True
            for sku_id, quantity in items_to_pickup.items():
                if warehouse.inventory.get(sku_id, 0) < quantity:
                    has_inventory = False
                    break

            if not has_inventory:
                continue

            # Optimize order sequence with Nearest Neighbor + 2-opt
            if len(batch_orders) > 1:
                optimized_sequence = nearest_neighbor_route(env, batch_orders, depot_node_id, distance_matrix)
                if len(optimized_sequence) > 2:
                    optimized_sequence = two_opt_optimize_route(env, optimized_sequence, depot_node_id, distance_matrix)
            else:
                optimized_sequence = batch_orders

            # Build route with optimized sequence
            route = build_route_for_orders(env, vehicle.id, optimized_sequence, warehouse_id,
                                           adjacency_list, available_inventory)

            if not route:
                # Try multi-warehouse route
                route = build_multi_warehouse_route(env, vehicle.id, optimized_sequence,
                                                   warehouse_id, adjacency_list, available_inventory)

            if route:
                best_batch = batch_orders
                best_route = route
                break  # Found a valid batch, use it

        if best_route:
            routes.append(best_route)
            used_vehicles.add(vehicle.id)

            # Remove assigned orders
            for order_id in best_batch:
                if order_id in remaining_orders:
                    remaining_orders.remove(order_id)

        vehicle_idx += 1

    return routes


def my_solver(env) -> Dict:
    """Main solver function - uses hybrid approach combining proposed algorithm with better clustering.

    This solver implements a hybrid approach that combines:
    - K-means clustering for geographic grouping (from proposed algorithm)
    - Haversine distance for accurate calculations (from proposed algorithm)
    - Nearest Neighbor + 2-opt optimization (from proposed algorithm)
    - Existing vehicle assignment logic for better fulfillment (from binary_tree solver)

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps
    """
    # Use the hybrid implementation
    solution = hybrid_proposed_solver(env)

    return solution


# Alias for backward compatibility with test files
solver = my_solver


if __name__ == '__main__':
    env = LogisticsEnvironment()
    solution = my_solver(env)
    print(f"\nSolution generated with {len(solution['routes'])} routes")
