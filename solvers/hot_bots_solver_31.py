#!/usr/bin/env python3
"""
Unified Modular VRP Solver for Robin Logistics Environment

This solver implements a comprehensive metaheuristic framework that combines
the best approaches from all existing solvers:
- STD (Spatial-Temporal-Demand) distance metrics from DRI solvers
- Binary Tree K-Means clustering with volume constraints
- 2-opt local search optimization
- Hybrid route construction (optimal for small, NN for large)
- Two-phase vehicle assignment with rescue phase

Framework Structure:
1. INITIALIZATION: Warehouse allocation, feature extraction, initial clustering
2. PERTURBATION: Cluster refinement, volume-constrained splitting
3. IMPROVEMENT: Route construction, local search, vehicle packing
4. SELECTION: Solution evaluation, acceptance criteria
5. STOPPING: Max iterations, time limit, no improvement counter
"""

import functools
import heapq
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, List, Optional, Tuple, Set, Any

import numpy as np
from robin_logistics import LogisticsEnvironment
from sklearn.cluster import KMeans, OPTICS
from sklearn.preprocessing import StandardScaler


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class SolverConfig:
    """Configuration for the unified modular solver."""
    
    # Initialization
    clustering_method: str = 'k-means'  # k-means, optics, binary-tree
    num_clusters: int = 5
    use_std_distance: bool = True  # Use STD distance metric
    
    # Perturbation
    volume_constraint: float = 2.8  # m³ for binary tree clustering
    use_binary_tree: bool = True
    perturbation_strength: float = 0.3  # 0-1, how much to perturb
    
    # Improvement
    local_search_method: str = '2-opt'  # 2-opt, swap, relocate, all
    route_construction: str = 'hybrid'  # nn, optimal, hybrid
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
    
    def __post_init__(self):
        """Adjust configuration based on problem characteristics."""
        pass


def get_solver_config(env: LogisticsEnvironment) -> SolverConfig:
    """Create solver configuration based on problem characteristics.
    
    Args:
        env: LogisticsEnvironment instance
        
    Returns:
        SolverConfig instance tuned for the problem
    """
    config = SolverConfig()
    
    # Adjust based on problem size
    order_count = len(env.get_all_order_ids())
    total_vehicles = sum(len(wh.vehicles) for wh in env.warehouses.values())
    
    # Adaptive clustering
    if order_count < 20:
        config.clustering_method = 'k-means'
        config.num_clusters = max(2, total_vehicles // 3)
        config.max_iterations = 30
    elif order_count < 60:
        config.clustering_method = 'k-means'
        config.num_clusters = max(3, min(total_vehicles // 2, order_count // 6))
        config.max_iterations = 50
    else:
        config.clustering_method = 'optics'
        config.num_clusters = max(5, min(total_vehicles // 2, order_count // 8))
        config.max_iterations = 100
        config.time_limit_seconds = 60.0
    
    # Adjust local search based on problem size
    if order_count > 80:
        config.local_search_method = '2-opt'  # Faster for large problems
    else:
        config.local_search_method = 'all'  # Use all operators for small problems
    
    return config


# ============================================================================
# HELPER FUNCTIONS - Distance and Pathfinding
# ============================================================================

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate haversine distance between two geographic coordinates.
    
    Args:
        lat1, lon1: First point coordinates
        lat2, lon2: Second point coordinates
        
    Returns:
        Distance in kilometers
    """
    R = 6371.0  # Earth radius in km
    
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    
    cos_angle = (math.sin(lat1_rad) * math.sin(lat2_rad) +
                 math.cos(lat1_rad) * math.cos(lat2_rad) * math.cos(lon1_rad - lon2_rad))
    cos_angle = max(-1.0, min(1.0, cos_angle))
    
    return math.acos(cos_angle) * R


@functools.lru_cache(maxsize=10000)
def cached_haversine_distance(node1_id: int, lat1: float, lon1: float,
                              node2_id: int, lat2: float, lon2: float) -> float:
    """Cached version of haversine distance."""
    return haversine_distance(lat1, lon1, lat2, lon2)


def dijkstra_shortest_path(env, adjacency_list: Dict, start_node: int, 
                           end_node: int) -> Optional[List[int]]:
    """Find shortest path using Dijkstra's algorithm.
    
    Args:
        env: LogisticsEnvironment instance
        adjacency_list: Graph adjacency list
        start_node: Starting node ID
        end_node: Target node ID
        
    Returns:
        List of node IDs or None if no path exists
    """
    if start_node == end_node:
        return [start_node]
    
    if start_node not in adjacency_list:
        return None
    
    pq = [(0, start_node)]
    distances = {start_node: 0}
    previous = {start_node: None}
    visited = set()
    
    while pq:
        current_distance, current_node = heapq.heappop(pq)
        
        if current_node in visited:
            continue
        
        visited.add(current_node)
        
        if current_node == end_node:
            path = []
            node = end_node
            while node is not None:
                path.append(node)
                node = previous[node]
            return list(reversed(path))
        
        for neighbor in adjacency_list.get(current_node, []):
            if neighbor in visited:
                continue
            
            edge_distance = env.get_distance(current_node, neighbor)
            if edge_distance is None:
                continue
            
            new_distance = current_distance + edge_distance
            
            if neighbor not in distances or new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = current_node
                heapq.heappush(pq, (new_distance, neighbor))
    
    return None


def bfs_shortest_path(start_node: int, end_node: int, 
                      adjacency_list: Dict[int, List[int]]) -> Optional[List[int]]:
    """Find shortest path using BFS (unweighted).
    
    Args:
        start_node: Starting node ID
        end_node: Target node ID
        adjacency_list: Graph adjacency list
        
    Returns:
        List of node IDs or None if no path exists
    """
    if start_node == end_node:
        return [start_node]
    
    queue = deque([start_node])
    visited = {start_node}
    parent_map = {start_node: None}
    
    while queue:
        current_node = queue.popleft()
        
        if current_node == end_node:
            break
        
        for neighbor in adjacency_list.get(current_node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                parent_map[neighbor] = current_node
                queue.append(neighbor)
    
    if end_node not in parent_map:
        return None
    
    path = []
    current = end_node
    while current is not None:
        path.append(current)
        current = parent_map.get(current)
    
    return path[::-1]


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


# ============================================================================
# PHASE 1: INITIALIZATION
# ============================================================================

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

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Dict mapping order_id to warehouse_id
    """
    order_allocations = {}

    for order_id in env.get_all_order_ids():
        order = env.orders[order_id]
        best_warehouse = None
        best_score = float('inf')

        for warehouse_id, warehouse in env.warehouses.items():
            # Check if warehouse has inventory
            has_inventory = True
            for sku_id, qty in order.requested_items.items():
                if warehouse.inventory.get(sku_id, 0) < qty:
                    has_inventory = False
                    break

            if not has_inventory:
                continue

            # Calculate distance
            wh_node = env.nodes[warehouse.location.id]
            order_node = env.nodes[order.destination.id]
            distance = haversine_distance(wh_node.lat, wh_node.lon,
                                         order_node.lat, order_node.lon)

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

        if best_warehouse:
            order_allocations[order_id] = best_warehouse
        else:
            # Fallback: assign to first warehouse with vehicles
            for warehouse_id, warehouse in env.warehouses.items():
                if warehouse.vehicles:
                    order_allocations[order_id] = warehouse_id
                    break

    return order_allocations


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


def perform_clustering(env, order_ids: List[str],
                      features: Dict[str, CustomerFeatures],
                      config: SolverConfig) -> Dict[str, List[str]]:
    """Perform clustering on orders.

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs
        features: Dict of customer features
        config: Solver configuration

    Returns:
        Dict mapping cluster_id to list of order_ids
    """
    # Extract locations for clustering
    locations = []
    for order_id in order_ids:
        feat = features[order_id]
        locations.append([feat.x, feat.y])

    locations_array = np.array(locations)

    if config.clustering_method == 'k-means':
        kmeans = KMeans(n_clusters=min(config.num_clusters, len(order_ids)),
                       random_state=42, n_init=10)
        labels = kmeans.fit_predict(locations_array)

        clusters = defaultdict(list)
        for i, order_id in enumerate(order_ids):
            clusters[f"cluster_{labels[i]}"].append(order_id)

        return dict(clusters)

    elif config.clustering_method == 'optics':
        # Normalize features
        scaler = StandardScaler()
        locations_scaled = scaler.fit_transform(locations_array)

        optics = OPTICS(min_samples=2, xi=0.05, min_cluster_size=0.1)
        labels = optics.fit_predict(locations_scaled)

        clusters = defaultdict(list)
        for i, order_id in enumerate(order_ids):
            cluster_id = labels[i]
            if cluster_id == -1:  # Noise points
                cluster_id = f"noise_{i}"
            clusters[f"cluster_{cluster_id}"].append(order_id)

        return dict(clusters)

    else:
        # Default: simple geographic clustering
        return {f"cluster_0": order_ids}


# ============================================================================
# PHASE 2: PERTURBATION
# ============================================================================

class BinaryTreeNode:
    """Binary Tree Node for volume-constrained clustering."""

    def __init__(self, data: List[str], env, volume_constraint: float = 2.8, random_state: int = 0):
        self.left = None
        self.right = None
        self.data = data
        self.env = env
        self.volume_constraint = volume_constraint
        self.random_state = random_state

        if len(data) > 1:
            branch, vol_branch = self._cluster_func(data)
            self._insert_func(branch, vol_branch)

    def _cluster_func(self, order_ids: List[str]) -> Tuple[List[List[str]], List[float]]:
        """Perform K-Means clustering with k=2."""
        locations = []
        for order_id in order_ids:
            order = self.env.orders[order_id]
            node = self.env.nodes[order.destination.id]
            locations.append([node.lat, node.lon])

        locations_array = np.array(locations)
        # Use random_state for variation across iterations
        kmeans = KMeans(n_clusters=2, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(locations_array)

        cluster_0 = [order_ids[i] for i in range(len(order_ids)) if labels[i] == 0]
        cluster_1 = [order_ids[i] for i in range(len(order_ids)) if labels[i] == 1]

        branch = [cluster_0, cluster_1]

        vol_branch = []
        for cluster in branch:
            total_volume = sum(calculate_order_weight_volume(self.env, oid)[1]
                             for oid in cluster)
            vol_branch.append(total_volume)

        return branch, vol_branch

    def _insert_func(self, branch: List[List[str]], vol_branch: List[float]):
        """Recursively create tree nodes based on volume constraints."""
        if max(vol_branch[0], vol_branch[1]) <= self.volume_constraint:
            return

        if vol_branch[0] > self.volume_constraint and len(branch[0]) > 1:
            self.left = BinaryTreeNode(branch[0], self.env, self.volume_constraint, self.random_state)

        if vol_branch[1] > self.volume_constraint and len(branch[1]) > 1:
            self.right = BinaryTreeNode(branch[1], self.env, self.volume_constraint, self.random_state)


def traverse_binary_tree(node: BinaryTreeNode, clusters: List[List[str]]):
    """Traverse binary tree to collect leaf clusters."""
    if node is None:
        return

    if node.left is None and node.right is None:
        # Leaf node
        clusters.append(node.data)
    else:
        if node.left:
            traverse_binary_tree(node.left, clusters)
        if node.right:
            traverse_binary_tree(node.right, clusters)


def apply_binary_tree_clustering(env, order_ids: List[str],
                                 volume_constraint: float = 2.8,
                                 random_state: int = 0) -> List[List[str]]:
    """Apply binary tree clustering with volume constraints.

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs
        volume_constraint: Maximum volume per cluster
        random_state: Random state for KMeans clustering

    Returns:
        List of clusters (each cluster is a list of order IDs)
    """
    if not order_ids:
        return []

    if len(order_ids) == 1:
        return [order_ids]

    root = BinaryTreeNode(order_ids, env, volume_constraint, random_state)
    clusters = []
    traverse_binary_tree(root, clusters)

    return clusters if clusters else [order_ids]


def perturb_solution(solution: Dict[str, Any], env: LogisticsEnvironment,
                    config: SolverConfig, iteration: int = 0) -> Dict[str, Any]:
    """Perturb solution by refining clusters with variation.

    Args:
        solution: Current solution
        env: LogisticsEnvironment instance
        config: Solver configuration
        iteration: Current iteration number for randomization

    Returns:
        Perturbed solution
    """
    print("Phase 2: Perturbation...")

    perturbed = solution.copy()
    perturbed['warehouse_clusters'] = {}

    for warehouse_id, order_ids in solution['warehouse_orders'].items():
        if not order_ids:
            continue

        if config.use_binary_tree:
            # Vary volume constraint slightly to create diversity
            # Use different constraints across iterations
            base_constraint = config.volume_constraint
            variation = 0.1 + (iteration % 5) * 0.1  # Vary between 0.1 and 0.5
            varied_constraint = base_constraint * (0.8 + variation)

            # Apply binary tree clustering with varied constraint and random state
            # Use iteration as random state to get different clusterings
            cluster_lists = apply_binary_tree_clustering(
                env, order_ids, varied_constraint, random_state=iteration
            )
            clusters = {f"cluster_{i}": cluster
                       for i, cluster in enumerate(cluster_lists)}
        else:
            # Use existing clusters with slight perturbation
            clusters = solution['warehouse_clusters'].get(warehouse_id, {})

        perturbed['warehouse_clusters'][warehouse_id] = clusters

    return perturbed


# ============================================================================
# PHASE 3: IMPROVEMENT
# ============================================================================

def nearest_neighbor_route(env, order_ids: List[str], start_node_id: int,
                          adjacency_list: Dict) -> List[str]:
    """Construct route using nearest neighbor heuristic.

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

        for order_id in remaining:
            order_node = env.orders[order_id].destination.id

            # Use haversine for speed
            curr_node_obj = env.nodes[current_node]
            order_node_obj = env.nodes[order_node]
            distance = haversine_distance(curr_node_obj.lat, curr_node_obj.lon,
                                         order_node_obj.lat, order_node_obj.lon)

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_order = order_id

        route.append(nearest_order)
        remaining.remove(nearest_order)
        current_node = env.orders[nearest_order].destination.id

    return route


def optimal_route_small(env, order_ids: List[str], start_node_id: int) -> List[str]:
    """Find optimal route for small number of orders using brute force.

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

    best_route = None
    best_distance = float('inf')

    for perm in permutations(order_ids):
        total_distance = 0
        current_node = start_node_id

        for order_id in perm:
            order_node = env.orders[order_id].destination.id
            curr_obj = env.nodes[current_node]
            order_obj = env.nodes[order_node]
            distance = haversine_distance(curr_obj.lat, curr_obj.lon,
                                         order_obj.lat, order_obj.lon)
            total_distance += distance
            current_node = order_node

        # Return to depot
        depot_obj = env.nodes[start_node_id]
        last_obj = env.nodes[current_node]
        total_distance += haversine_distance(last_obj.lat, last_obj.lon,
                                            depot_obj.lat, depot_obj.lon)

        if total_distance < best_distance:
            best_distance = total_distance
            best_route = list(perm)

    return best_route if best_route else order_ids


def two_opt_optimization(env, route: List[str], start_node_id: int) -> List[str]:
    """Apply 2-opt local search to improve route.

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

    while improved:
        improved = False

        for i in range(len(best_route) - 1):
            for j in range(i + 2, len(best_route)):
                # Try reversing segment [i+1:j+1]
                new_route = best_route[:i+1] + best_route[i+1:j+1][::-1] + best_route[j+1:]

                # Calculate improvement
                if calculate_route_distance(env, new_route, start_node_id) < \
                   calculate_route_distance(env, best_route, start_node_id):
                    best_route = new_route
                    improved = True
                    break

            if improved:
                break

    return best_route


def calculate_route_distance(env, route: List[str], start_node_id: int) -> float:
    """Calculate total distance for a route.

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

    for order_id in route:
        order_node = env.orders[order_id].destination.id
        curr_obj = env.nodes[current_node]
        order_obj = env.nodes[order_node]
        distance = haversine_distance(curr_obj.lat, curr_obj.lon,
                                     order_obj.lat, order_obj.lon)
        total_distance += distance
        current_node = order_node

    # Return to depot
    depot_obj = env.nodes[start_node_id]
    last_obj = env.nodes[current_node]
    total_distance += haversine_distance(last_obj.lat, last_obj.lon,
                                        depot_obj.lat, depot_obj.lon)

    return total_distance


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

                # Try to fit as many orders as possible
                batch = []
                batch_weight = 0.0
                batch_volume = 0.0

                for order_id in remaining:
                    w, v = calculate_order_weight_volume(env, order_id)
                    # Use strict inequality to avoid floating point issues
                    # and ensure we never exceed capacity
                    if (batch_weight + w < vehicle.capacity_weight and
                        batch_volume + v < vehicle.capacity_volume):
                        batch.append(order_id)
                        batch_weight += w
                        batch_volume += v

                if not batch:
                    vehicle_idx += 1
                    continue

                # Construct route for this batch
                if config.route_construction == 'optimal' and \
                   len(batch) <= config.max_route_size_for_optimal:
                    ordered_batch = optimal_route_small(env, batch, warehouse_node)
                elif config.route_construction == 'hybrid' and \
                     len(batch) <= config.max_route_size_for_optimal:
                    ordered_batch = optimal_route_small(env, batch, warehouse_node)
                else:
                    ordered_batch = nearest_neighbor_route(env, batch, warehouse_node,
                                                          adjacency_list)

                # Apply local search
                if config.local_search_method in ['2-opt', 'all']:
                    ordered_batch = two_opt_optimization(env, ordered_batch, warehouse_node)

                # Construct detailed route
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

    # Rescue phase for unassigned orders
    if config.rescue_phase_enabled:
        all_order_ids = set(solution['order_allocations'].keys())
        unassigned = all_order_ids - assigned_orders

        if unassigned:
            print(f"  Rescue phase: {len(unassigned)} unassigned orders")
            rescue_routes = rescue_phase(env, list(unassigned), adjacency_list, config, used_vehicles)
            all_routes.extend(rescue_routes)
            for route in rescue_routes:
                for step in route['steps']:
                    for delivery in step['deliveries']:
                        assigned_orders.add(delivery['order_id'])

    # Update solution
    improved = solution.copy()
    improved['routes'] = all_routes
    improved['cost'] = calculate_solution_cost(env, all_routes)
    improved['fulfillment_rate'] = len(assigned_orders) / max(1, len(solution['order_allocations']))

    print(f"  Generated {len(all_routes)} routes, fulfillment: {improved['fulfillment_rate']:.1%}")

    return improved


def rescue_phase(env, unassigned_orders: List[str], adjacency_list: Dict,
                config: SolverConfig, used_vehicles: set) -> List[Dict]:
    """Rescue phase to assign leftover orders using best insertion.

    Args:
        env: LogisticsEnvironment instance
        unassigned_orders: List of unassigned order IDs
        adjacency_list: Road network
        config: Solver configuration
        used_vehicles: Set of already used vehicle IDs

    Returns:
        List of rescue routes
    """
    rescue_routes = []
    remaining = unassigned_orders.copy()

    # Try each warehouse
    for warehouse_id, warehouse in env.warehouses.items():
        if not remaining:
            break

        warehouse_node = warehouse.location.id
        # Only use vehicles that haven't been used yet
        available_vehicles = [v for v in warehouse.vehicles if v.id not in used_vehicles]

        for vehicle in available_vehicles:
            if not remaining:
                break

            # Try to fit orders
            batch = []
            batch_weight = 0.0
            batch_volume = 0.0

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
                # Use strict inequality to avoid floating point issues
                # and ensure we never exceed capacity
                if (batch_weight + w < vehicle.capacity_weight and
                    batch_volume + v < vehicle.capacity_volume):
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
                    used_vehicles.add(vehicle.id)  # Mark vehicle as used
                    for order_id in batch:
                        if order_id in remaining:
                            remaining.remove(order_id)

    return rescue_routes


def calculate_solution_cost(env, routes: List[Dict]) -> float:
    """Calculate total cost of solution.

    Args:
        env: LogisticsEnvironment instance
        routes: List of routes

    Returns:
        Total cost (fixed + variable)
    """
    total_cost = 0.0

    for route in routes:
        vehicle = env.get_vehicle_by_id(route['vehicle_id'])
        total_cost += vehicle.fixed_cost

        # Calculate distance
        for i in range(len(route['steps']) - 1):
            node1 = route['steps'][i]['node_id']
            node2 = route['steps'][i + 1]['node_id']

            distance = env.get_distance(node1, node2)
            if distance:
                total_cost += distance * vehicle.cost_per_km

    return total_cost


# ============================================================================
# PHASE 4: SELECTION
# ============================================================================

def select_solution(current: Dict[str, Any], candidate: Dict[str, Any],
                   config: SolverConfig) -> Dict[str, Any]:
    """Select between current and candidate solution.

    Args:
        current: Current solution
        candidate: Candidate solution
        config: Solver configuration

    Returns:
        Selected solution
    """
    if config.acceptance_criteria == 'greedy':
        # Prioritize fulfillment rate first, then cost
        # A solution with higher fulfillment is always better
        if candidate['fulfillment_rate'] > current['fulfillment_rate']:
            return candidate
        elif candidate['fulfillment_rate'] == current['fulfillment_rate']:
            # Same fulfillment, prefer lower cost
            if candidate['cost'] < current['cost']:
                return candidate
            else:
                return current
        else:
            # Lower fulfillment rate
            # Only accept if cost is significantly better (>10% improvement)
            cost_improvement = (current['cost'] - candidate['cost']) / max(1, current['cost'])
            if cost_improvement > 0.1:
                return candidate
            else:
                return current

    elif config.acceptance_criteria == 'threshold':
        # Accept if within threshold
        improvement = (current['cost'] - candidate['cost']) / max(1, current['cost'])
        if improvement > -config.threshold_value:
            return candidate
        else:
            return current

    else:
        # Default: prioritize fulfillment
        if candidate['fulfillment_rate'] > current['fulfillment_rate']:
            return candidate
        elif candidate['fulfillment_rate'] == current['fulfillment_rate']:
            return candidate if candidate['cost'] < current['cost'] else current
        else:
            return current


# ============================================================================
# STOPPING CRITERIA AND MAIN SOLVER
# ============================================================================

def should_stop(iteration: int, best_solution: Dict[str, Any],
               no_improvement_count: int, start_time: float,
               config: SolverConfig) -> bool:
    """Check if solver should stop.

    Args:
        iteration: Current iteration number
        best_solution: Best solution found so far
        no_improvement_count: Number of iterations without improvement
        start_time: Start time of solver
        config: Solver configuration

    Returns:
        True if should stop
    """
    # Max iterations
    if iteration >= config.max_iterations:
        print(f"  Stopping: Max iterations ({config.max_iterations}) reached")
        return True

    # Time limit
    elapsed = time.time() - start_time
    if elapsed >= config.time_limit_seconds:
        print(f"  Stopping: Time limit ({config.time_limit_seconds}s) reached")
        return True

    # No improvement
    if no_improvement_count >= config.no_improvement_limit:
        print(f"  Stopping: No improvement for {config.no_improvement_limit} iterations")
        return True

    # Perfect solution
    if best_solution['fulfillment_rate'] >= 1.0 and best_solution['cost'] < float('inf'):
        print(f"  Stopping: Perfect solution found (100% fulfillment)")
        return True

    return False


def my_solver(env: LogisticsEnvironment) -> Dict:
    """Main solver implementing the unified modular metaheuristic framework.

    This solver combines the best approaches from all existing solvers:
    - STD distance metrics and clustering from DRI solvers (10, 11)
    - Binary Tree K-Means with volume constraints from solvers (5, 7, 18)
    - 2-opt local search from hybrid solvers (26, 27)
    - Rescue phase from solver 21
    - Adaptive configuration based on problem size

    Framework phases:
    1. INITIALIZATION: Warehouse allocation, feature extraction, clustering
    2. PERTURBATION: Cluster refinement, volume-constrained splitting
    3. IMPROVEMENT: Route construction, local search, vehicle packing
    4. SELECTION: Solution evaluation, acceptance criteria
    5. STOPPING: Max iterations, time limit, no improvement counter

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Solution dict with routes
    """
    print("=" * 70)
    print("UNIFIED MODULAR VRP SOLVER")
    print("=" * 70)

    start_time = time.time()

    # Get adaptive configuration
    config = get_solver_config(env)

    print(f"\nConfiguration:")
    print(f"  Clustering: {config.clustering_method}")
    print(f"  Num clusters: {config.num_clusters}")
    print(f"  Route construction: {config.route_construction}")
    print(f"  Local search: {config.local_search_method}")
    print(f"  Max iterations: {config.max_iterations}")
    print(f"  Time limit: {config.time_limit_seconds}s")
    print()

    # Phase 1: Initialize
    solution = initialize_solution(env, config)

    # Phase 3: Improve initial solution (skip perturbation for first iteration)
    solution = improve_solution(solution, env, config)

    best_solution = solution.copy()
    no_improvement_count = 0

    print(f"\nInitial solution: cost={solution['cost']:.2f}, "
          f"fulfillment={solution['fulfillment_rate']:.1%}")
    print()

    # Iterative improvement loop
    for iteration in range(1, config.max_iterations):
        print(f"Iteration {iteration}/{config.max_iterations}")

        # Phase 2: Perturb (pass iteration for randomization)
        candidate = perturb_solution(solution, env, config, iteration)

        # Phase 3: Improve
        candidate = improve_solution(candidate, env, config)

        print(f"  Candidate: cost={candidate['cost']:.2f}, fulfillment={candidate['fulfillment_rate']:.1%}")
        print(f"  Current:   cost={solution['cost']:.2f}, fulfillment={solution['fulfillment_rate']:.1%}")
        print(f"  Best:      cost={best_solution['cost']:.2f}, fulfillment={best_solution['fulfillment_rate']:.1%}")

        # Phase 4: Select between current solution and candidate
        solution = select_solution(solution, candidate, config)

        # Update best solution - compare both solution and candidate against best
        # This ensures we don't miss a good candidate that was rejected by select_solution
        # Prioritize fulfillment rate first, then cost
        improved = False

        def is_better(sol1, sol2):
            """Check if sol1 is better than sol2 (prioritize fulfillment, then cost)."""
            if sol1['fulfillment_rate'] > sol2['fulfillment_rate']:
                return True
            elif sol1['fulfillment_rate'] == sol2['fulfillment_rate']:
                return sol1['cost'] < sol2['cost']
            return False

        # Check if candidate is better than best
        if is_better(candidate, best_solution):
            best_solution = candidate.copy()
            improved = True
            print(f"  *** New best from candidate: cost={best_solution['cost']:.2f}, "
                  f"fulfillment={best_solution['fulfillment_rate']:.1%}")
        # Check if current solution is better than best
        elif is_better(solution, best_solution):
            best_solution = solution.copy()
            improved = True
            print(f"  *** New best from solution: cost={best_solution['cost']:.2f}, "
                  f"fulfillment={best_solution['fulfillment_rate']:.1%}")

        if improved:
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Check stopping criteria
        if should_stop(iteration, best_solution, no_improvement_count,
                      start_time, config):
            break

        print()

    elapsed = time.time() - start_time

    print()
    print("=" * 70)
    print("SOLVER COMPLETE")
    print("=" * 70)
    print(f"Time elapsed: {elapsed:.2f}s")
    print(f"Best cost: {best_solution['cost']:.2f}")
    print(f"Fulfillment rate: {best_solution['fulfillment_rate']:.1%}")
    print(f"Routes generated: {len(best_solution['routes'])}")
    print("=" * 70)

    return {"routes": best_solution['routes']}


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    # Test the solver
    env = LogisticsEnvironment()
    solution = my_solver(env)
    print(f"\nFinal solution: {len(solution['routes'])} routes")

