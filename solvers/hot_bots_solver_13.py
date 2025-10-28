#!/usr/bin/env python3

#pip install robin-logistics-env  --- Before first run install in the terminal
"""
Contestant solver for the Robin Logistics Environment.

Generates a valid solution using basic assignment and BFS-based routing.
"""
from robin_logistics import LogisticsEnvironment
from typing import Dict, List, Optional, Tuple, Set
from collections import deque, defaultdict
import heapq
import math
import numpy as np


class KMeans:
    """Custom K-Means clustering implementation that replicates scikit-learn's KMeans interface.


    This implementation uses numpy for efficient computation and provides the same API
    as sklearn.cluster.KMeans for compatibility with existing code.
    """

    def __init__(self, n_clusters=8, random_state=None, n_init=10, max_iter=300, tol=1e-4):
        """Initialize KMeans clustering.

        Args:
            n_clusters: Number of clusters to form
            random_state: Random seed for reproducible results
            n_init: Number of random initializations to try
            max_iter: Maximum number of iterations for a single run
            tol: Tolerance for convergence
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol

        # Attributes set after fitting
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None

        # Set random seed if provided
        if random_state is not None:
            np.random.seed(random_state)

    def _initialize_centroids(self, X, n_clusters):
        """Initialize centroids randomly from data points."""
        n_samples, n_features = X.shape

        if n_clusters >= n_samples:
            # If we have more clusters than data points, use all data points as centroids
            centroids = X.copy()
            # Add random centroids if needed
            while centroids.shape[0] < n_clusters:
                random_idx = np.random.randint(0, n_samples)
                centroids = np.vstack([centroids, X[random_idx:random_idx+1]])
            return centroids

        # Randomly select n_clusters points as initial centroids
        indices = np.random.choice(n_samples, n_clusters, replace=False)
        return X[indices].copy()

    def _assign_clusters(self, X, centroids):
        """Assign each data point to the nearest centroid."""
        # Calculate distances from each point to each centroid
        distances = np.sqrt(((X - centroids[:, np.newaxis])**2).sum(axis=2))
        # Return the index of the closest centroid for each point
        return np.argmin(distances, axis=0)

    def _update_centroids(self, X, labels, n_clusters):
        """Update centroids based on current cluster assignments."""
        n_features = X.shape[1]
        new_centroids = np.zeros((n_clusters, n_features))

        for k in range(n_clusters):
            cluster_mask = labels == k
            if np.any(cluster_mask):
                new_centroids[k] = X[cluster_mask].mean(axis=0)
            else:
                # If cluster is empty, reinitialize with a random data point
                random_idx = np.random.randint(0, X.shape[0])
                new_centroids[k] = X[random_idx]

        return new_centroids

    def _calculate_inertia(self, X, labels, centroids):
        """Calculate the sum of squared distances from points to their centroids."""
        inertia = 0.0
        for k in range(len(centroids)):
            cluster_mask = labels == k
            if np.any(cluster_mask):
                cluster_points = X[cluster_mask]
                centroid = centroids[k]
                inertia += np.sum((cluster_points - centroid) ** 2)
        return inertia

    def _kmeans_single_run(self, X):
        """Perform a single K-means run."""
        n_samples, n_features = X.shape

        # Handle edge cases
        if self.n_clusters >= n_samples:
            # More clusters than data points
            centroids = X.copy()
            while centroids.shape[0] < self.n_clusters:
                random_idx = np.random.randint(0, n_samples)
                centroids = np.vstack([centroids, X[random_idx:random_idx+1]])
            labels = np.arange(n_samples)
            inertia = 0.0  # Perfect clustering
            return centroids, labels, inertia, 1

        # Initialize centroids
        centroids = self._initialize_centroids(X, self.n_clusters)

        for iteration in range(self.max_iter):
            # Assign points to clusters
            labels = self._assign_clusters(X, centroids)

            # Update centroids
            new_centroids = self._update_centroids(X, labels, self.n_clusters)

            # Check for convergence
            centroid_shift = np.sqrt(np.sum((centroids - new_centroids) ** 2, axis=1))
            if np.all(centroid_shift <= self.tol):
                break

            centroids = new_centroids

        # Calculate final inertia
        inertia = self._calculate_inertia(X, labels, centroids)

        return centroids, labels, inertia, iteration + 1

    def fit(self, X):
        """Fit K-means clustering to data.

        Args:
            X: Array-like of shape (n_samples, n_features) or list of data points

        Returns:
            self
        """
        # Convert input to numpy array
        X = np.asarray(X)

        if X.size == 0:
            raise ValueError("Cannot fit empty data")

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        best_inertia = float('inf')
        best_centroids = None
        best_labels = None
        best_n_iter = 0

        # Try multiple random initializations
        for _ in range(self.n_init):
            centroids, labels, inertia, n_iter = self._kmeans_single_run(X)

            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = centroids
                best_labels = labels
                best_n_iter = n_iter

        # Store results
        self.cluster_centers_ = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter

        return self

    def predict(self, X):
        """Predict cluster labels for new data points.

        Args:
            X: Array-like of shape (n_samples, n_features) or list of data points

        Returns:
            Array of cluster labels
        """
        if self.cluster_centers_ is None:
            raise ValueError("Model has not been fitted yet")

        # Convert input to numpy array
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        return self._assign_clusters(X, self.cluster_centers_)

    def fit_predict(self, X):
        """Fit the model and predict cluster labels.

        Args:
            X: Array-like of shape (n_samples, n_features) or list of data points

        Returns:
            Array of cluster labels
        """
        self.fit(X)
        return self.labels_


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

            # Calculate distance to neighbor
            # Use env.get_distance if available, otherwise use Euclidean distance
            edge_distance = env.get_distance(current_node, neighbor)
            if edge_distance is None:
                # Fallback to Euclidean distance
                node1 = env.nodes[current_node]
                node2 = env.nodes[neighbor]
                edge_distance = math.sqrt((node2.lat - node1.lat)**2 + (node2.lon - node1.lon)**2)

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

        # Convert to numpy array for our custom KMeans implementation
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


def cluster_orders_by_warehouse_with_binary_tree(env, order_allocations: Dict[str, str],
                                                  volume_constraint: float = 2.8) -> Dict[str, List[List[str]]]:
    """Group orders by warehouse and apply binary tree K-Means clustering.

    This function implements the optimization technique from improvement.md:
    - First groups orders by warehouse
    - Then applies binary tree K-Means clustering to each warehouse's orders
    - Ensures each cluster satisfies the volume constraint

    Args:
        env: LogisticsEnvironment instance
        order_allocations: Dict mapping order_id to warehouse_id
        volume_constraint: Maximum volume in m³ for a cluster (default 2.8)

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

        # Apply binary tree K-Means clustering with volume constraints
        clusters = binary_tree_kmeans_clustering(env, order_ids, volume_constraint)
        warehouse_order_clusters[warehouse_id] = clusters

    return dict(warehouse_order_clusters)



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


def assign_vehicles_to_orders_with_clusters(env, warehouse_id: str, order_clusters: List[List[str]],
                                            adjacency_list: Dict) -> List[Dict]:
    """Assign vehicles to orders using cluster information as spatial hints.

    This function uses the cluster information to prioritize spatially close orders
    while still allowing cross-cluster optimization for better vehicle utilization.

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        order_clusters: List of order clusters (each cluster is a list of order IDs)
        adjacency_list: Road network adjacency list

    Returns:
        List of route dicts
    """
    if not order_clusters:
        return []

    # Flatten all clusters but maintain order (clusters are already spatially organized)
    all_orders = []
    for cluster in order_clusters:
        all_orders.extend(cluster)

    # Use the standard vehicle assignment function
    # The spatial organization from clustering is preserved in the order
    return assign_vehicles_to_orders(env, warehouse_id, all_orders, adjacency_list)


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

    # Phase 1: Allocate orders to warehouses
    print("Phase 1: Allocating orders to warehouses...")
    order_allocations = allocate_orders_to_warehouses(env)
    print(f"  Allocated {len(order_allocations)} orders to warehouses")

    # Phase 2: Apply Binary Tree K-Means clustering with volume constraints
    print("Phase 2: Applying Binary Tree K-Means clustering...")
    warehouse_order_clusters = cluster_orders_by_warehouse_with_binary_tree(
        env, order_allocations, volume_constraint=2.8
    )

    total_clusters = sum(len(clusters) for clusters in warehouse_order_clusters.values())
    print(f"  Created {total_clusters} volume-constrained clusters across {len(warehouse_order_clusters)} warehouses")
    for wh_id, clusters in warehouse_order_clusters.items():
        total_orders = sum(len(cluster) for cluster in clusters)
        print(f"    {wh_id}: {len(clusters)} clusters with {total_orders} orders")

    # Phase 3: Build routes using cluster information
    print("Phase 3: Building routes with cluster-aware assignment...")
    all_routes = []

    for warehouse_id, order_clusters in warehouse_order_clusters.items():
        print(f"  Building routes for {warehouse_id} with {len(order_clusters)} clusters...")

        # Flatten all clusters into a single list while preserving cluster information
        # This allows vehicle assignment to pack orders efficiently while respecting spatial clustering
        all_orders = []
        for cluster in order_clusters:
            all_orders.extend(cluster)

        print(f"    Total orders: {len(all_orders)}")

        # Assign vehicles to all orders (allows efficient packing across clusters)
        routes = assign_vehicles_to_orders(env, warehouse_id, all_orders, adjacency_list)
        all_routes.extend(routes)
        print(f"    Created {len(routes)} routes")

    solution = {"routes": all_routes}
    print(f"Binary Tree K-Means cluster solver complete: {len(all_routes)} total routes")

    return solution



# Main solver function (used by dashboard and headless runners)


def binary_tree_cluster_solver_v2(env) -> Dict:
    """Improved Binary Tree K-Means solver with cluster-aware vehicle assignment.

    This version uses cluster information as spatial hints while allowing
    cross-cluster optimization for better vehicle utilization.

    Implements the optimization technique from improvement.md with improved integration:
    - Phase 1: Allocate orders to warehouses
    - Phase 2: Apply Binary Tree K-Means clustering with volume constraints (2.8 m³)
    - Phase 3: Cluster-aware route construction that respects spatial locality

    Args:
        env: LogisticsEnvironment instance

    Returns:
        A complete solution dict with routes and sequential steps
    """
    print("Starting Binary Tree K-Means cluster solver v2 (cluster-aware)...")

    # Get road network for pathfinding
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Phase 1: Allocate orders to warehouses
    print("Phase 1: Allocating orders to warehouses...")
    order_allocations = allocate_orders_to_warehouses(env)
    print(f"  Allocated {len(order_allocations)} orders to warehouses")

    # Phase 2: Apply Binary Tree K-Means clustering with volume constraints
    print("Phase 2: Applying Binary Tree K-Means clustering...")
    warehouse_order_clusters = cluster_orders_by_warehouse_with_binary_tree(
        env, order_allocations, volume_constraint=2.8
    )

    total_clusters = sum(len(clusters) for clusters in warehouse_order_clusters.values())
    print(f"  Created {total_clusters} volume-constrained clusters across {len(warehouse_order_clusters)} warehouses")
    for wh_id, clusters in warehouse_order_clusters.items():
        total_orders = sum(len(cluster) for cluster in clusters)
        print(f"    {wh_id}: {len(clusters)} clusters with {total_orders} orders")

    # Phase 3: Build routes with cluster-aware assignment
    print("Phase 3: Building routes with cluster-aware vehicle assignment...")
    all_routes = []

    for warehouse_id, order_clusters in warehouse_order_clusters.items():
        print(f"  Building routes for {warehouse_id} with {len(order_clusters)} clusters...")

        # Use cluster-aware vehicle assignment
        routes = assign_vehicles_to_orders_with_clusters(
            env, warehouse_id, order_clusters, adjacency_list
        )
        all_routes.extend(routes)
        print(f"    Created {len(routes)} routes")

    solution = {"routes": all_routes}
    print(f"Binary Tree K-Means cluster solver v2 complete: {len(all_routes)} total routes")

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
    return binary_tree_cluster_solver(env)


if __name__ == '__main__':
    env = LogisticsEnvironment()
    solution = my_solver(env)
    print(f"\nSolution generated with {len(solution['routes'])} routes")

