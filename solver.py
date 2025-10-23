#!/usr/bin/env python3
"""
DRI (Decompose-Route-Improve) Solver for VRPTW
Based on the algorithmic framework described in Solver.md

This solver implements a three-phase approach:
1. Decomposition: Cluster customers using spatial-temporal-demand features
2. Routing: Solve sub-VRPTWs independently
3. Improvement: Apply local search to improve the combined solution
"""

from robin_logistics import LogisticsEnvironment
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict, deque
import math
import heapq
import numpy as np
from dataclasses import dataclass


# ============================================================================
# Core Data Structures
# ============================================================================

@dataclass
class CustomerFeatures:
    """Customer vertex representation with spatial, temporal, and demand features."""
    customer_id: str
    x: float  # longitude
    y: float  # latitude
    theta: float  # polar angle with respect to depot
    e: float  # earliest time window (opening time)
    l: float  # latest time window (closing time)
    s: float  # service time
    d: float  # demand (weight or volume)

    def __init__(self, customer_id: str, x: float, y: float, theta: float,
                 e: float = 0.0, l: float = float('inf'), s: float = 0.0, d: float = 0.0):
        self.customer_id = customer_id
        self.x = x
        self.y = y
        self.theta = theta
        self.e = e
        self.l = l
        self.s = s
        self.d = d


# ============================================================================
# Similarity Metrics
# ============================================================================

def calculate_euclidean_distance(x1: float, y1: float, x2: float, y2: float) -> float:
    """Calculate Euclidean distance between two points."""
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)


def calculate_polar_angle(x: float, y: float, depot_x: float, depot_y: float) -> float:
    """Calculate polar coordinate angle θ with respect to depot.

    Args:
        x, y: Customer coordinates
        depot_x, depot_y: Depot coordinates

    Returns:
        Angle in range (-π, π]
    """
    dx = x - depot_x
    dy = y - depot_y

    theta = math.atan2(dy, dx)

    # Adjust range according to equation (9) in Solver.md
    # θ ∈ (-π, 0) if y - y_w < 0
    # θ ∈ [0, π] if y - y_w ≥ 0
    return theta


def calculate_spatial_similarity(feat_i: CustomerFeatures, feat_j: CustomerFeatures) -> float:
    """Calculate spatial similarity S^s_{i,j} between two customers.

    This is the base spatial distance that will be penalized by temporal and demand factors.
    """
    return calculate_euclidean_distance(feat_i.x, feat_i.y, feat_j.x, feat_j.y)


def calculate_max_scheduling_flexibility(feat_i: CustomerFeatures, feat_j: CustomerFeatures,
                                         travel_time: float) -> float:
    """Calculate maximum scheduling flexibility f_{i,j} as defined in equation (11).

    f_{i,j} = l_j - (e_i + s_i + t_{i,j})

    Args:
        feat_i: Features of customer i
        feat_j: Features of customer j
        travel_time: Travel time from i to j

    Returns:
        Maximum scheduling flexibility (can be negative if infeasible)
    """
    return feat_j.l - (feat_i.e + feat_i.s + travel_time)


def calculate_min_waiting_time(feat_i: CustomerFeatures, feat_j: CustomerFeatures,
                               travel_time: float) -> float:
    """Calculate minimum waiting time h_{i,j} as defined in equation (12).

    h_{i,j} = max{e_j - (l_i + s_i + t_{i,j}), 0}

    Args:
        feat_i: Features of customer i
        feat_j: Features of customer j
        travel_time: Travel time from i to j

    Returns:
        Minimum waiting time (non-negative)
    """
    return max(feat_j.e - (feat_i.l + feat_i.s + travel_time), 0.0)


def calculate_std_distance(feat_i: CustomerFeatures, feat_j: CustomerFeatures,
                          travel_time: float, vehicle_capacity: float,
                          depot_time_window: float) -> float:
    """Calculate Spatial-Temporal-Demand (STD) distance S^std_{i,j} as defined in equation (13).

    S^std_{i,j} = S^s_{i,j} * (2 - (f_{i,j} - h_{i,j})/(l_w - e_w) + (d_i + d_j)/Q)

    Args:
        feat_i: Features of customer i
        feat_j: Features of customer j
        travel_time: Travel time from i to j
        vehicle_capacity: Vehicle capacity Q
        depot_time_window: Depot time window length (l_w - e_w)

    Returns:
        STD distance (penalized spatial distance)
    """
    spatial_dist = calculate_spatial_similarity(feat_i, feat_j)

    f_ij = calculate_max_scheduling_flexibility(feat_i, feat_j, travel_time)
    h_ij = calculate_min_waiting_time(feat_i, feat_j, travel_time)

    # Temporal penalty
    if depot_time_window > 0:
        temporal_factor = (f_ij - h_ij) / depot_time_window
    else:
        temporal_factor = 0.0


    # Capacity penalty
    if vehicle_capacity > 0:
        capacity_factor = (feat_i.d + feat_j.d) / vehicle_capacity
    else:
        capacity_factor = 0.0

    # Apply penalization formula (13)
    penalty = 2.0 - temporal_factor + capacity_factor

    return spatial_dist * penalty


def calculate_symmetric_std_distance(feat_i: CustomerFeatures, feat_j: CustomerFeatures,
                                     travel_time_ij: float, travel_time_ji: float,
                                     vehicle_capacity: float, depot_time_window: float) -> float:
    """Calculate symmetric STD distance S̄^std_{i,j} as defined in equation (14).

    S̄^std_{i,j} = min{S^std_{i,j}, S^std_{j,i}}

    Takes the minimum to ensure the similarity measure represents the arc that
    contributes best to the routing problem.
    """
    std_ij = calculate_std_distance(feat_i, feat_j, travel_time_ij, vehicle_capacity, depot_time_window)
    std_ji = calculate_std_distance(feat_j, feat_i, travel_time_ji, vehicle_capacity, depot_time_window)

    return min(std_ij, std_ji)


# ============================================================================
# Helper Functions for Environment Integration
# ============================================================================

def extract_customer_features(env: LogisticsEnvironment, order_id: str,
                             depot_node_id: int) -> CustomerFeatures:
    """Extract customer features from an order in the environment.

    Args:
        env: LogisticsEnvironment instance
        order_id: Order ID
        depot_node_id: Depot/warehouse node ID

    Returns:
        CustomerFeatures object
    """
    order = env.orders[order_id]
    dest_node = env.nodes[order.destination.id]
    depot_node = env.nodes[depot_node_id]

    # Calculate polar angle
    theta = calculate_polar_angle(dest_node.lon, dest_node.lat,
                                  depot_node.lon, depot_node.lat)

    # Calculate total demand (weight)
    total_weight = 0.0
    total_volume = 0.0
    for sku_id, quantity in order.requested_items.items():
        sku = env.skus[sku_id]
        total_weight += sku.weight * quantity
        total_volume += sku.volume * quantity

    # For now, use weight as demand; could also use volume or combined metric
    demand = total_weight

    # Time windows - using simplified approach (can be extended)
    # For this implementation, we'll use default values since the environment
    # doesn't explicitly provide time windows
    e = 0.0  # earliest time
    l = 24.0 * 3600.0  # latest time (24 hours in seconds)
    s = 300.0  # service time (5 minutes in seconds)

    return CustomerFeatures(
        customer_id=order_id,
        x=dest_node.lon,
        y=dest_node.lat,
        theta=theta,
        e=e,
        l=l,
        s=s,
        d=demand
    )


def get_travel_time(env: LogisticsEnvironment, node_i: int, node_j: int,
                   avg_speed_kmh: float = 50.0) -> float:
    """Estimate travel time between two nodes.

    Args:
        env: LogisticsEnvironment instance
        node_i: Starting node ID
        node_j: Ending node ID
        avg_speed_kmh: Average speed in km/h

    Returns:
        Travel time in seconds
    """
    distance_km = env.get_distance(node_i, node_j)
    if distance_km is None:
        # Fallback to Euclidean distance
        node1 = env.nodes[node_i]
        node2 = env.nodes[node_j]
        # Approximate conversion: 1 degree ≈ 111 km
        distance_km = calculate_euclidean_distance(node1.lon, node1.lat,
                                                   node2.lon, node2.lat) * 111.0

    # Convert to time in seconds
    travel_time_hours = distance_km / avg_speed_kmh
    travel_time_seconds = travel_time_hours * 3600.0

    return travel_time_seconds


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



# ============================================================================
# Decomposition Phase: Clustering Algorithms
# ============================================================================

def k_medoids_clustering(customer_features: Dict[str, CustomerFeatures],
                        similarity_matrix: Dict[Tuple[str, str], float],
                        q: int, max_iterations: int = 100) -> Dict[str, List[str]]:
    """K-medoids clustering algorithm as described in Algorithm 1.

    Minimizes the sum of distances from customers to their cluster medoid.

    Args:
        customer_features: Dict mapping customer_id to CustomerFeatures
        similarity_matrix: Precomputed symmetric STD distances
        q: Number of clusters
        max_iterations: Maximum number of iterations

    Returns:
        Dict mapping cluster_id to list of customer_ids
    """
    customer_ids = list(customer_features.keys())
    n = len(customer_ids)

    if q >= n:
        # Each customer in its own cluster
        return {f"cluster_{i}": [cid] for i, cid in enumerate(customer_ids)}

    # Step 1: Initialize medoids using equation (16)
    # Calculate v_i for each customer (similarity to all others)
    # v_i = Σ(j∈Vc) S^std(i,j) / Σ(l∈Vc) S^std(j,l)
    # Select customers with LOWEST v_i (most similar = smallest total distance)

    # Calculate denominator once (sum of all pairwise distances)
    denominator = sum(similarity_matrix.get((j, l), similarity_matrix.get((l, j), float('inf')))
                     for j in customer_ids for l in customer_ids if j != l)

    v_scores = {}
    for i in customer_ids:
        # Sum of STD distances from i to all others
        numerator = sum(similarity_matrix.get((i, j), similarity_matrix.get((j, i), float('inf')))
                       for j in customer_ids if j != i)

        v_scores[i] = numerator / denominator if denominator > 0 else 0.0

    # Select q customers with LOWEST v_i as initial medoids (most similar to all others)
    medoids = sorted(customer_ids, key=lambda x: v_scores[x])[:q]

    # Iterative refinement
    for iteration in range(max_iterations):
        # Step 2: Assign customers to nearest medoid
        clusters = {medoid: [] for medoid in medoids}

        for customer_id in customer_ids:
            # Find nearest medoid
            min_dist = float('inf')
            nearest_medoid = medoids[0]

            for medoid in medoids:
                dist = similarity_matrix.get((customer_id, medoid),
                                            similarity_matrix.get((medoid, customer_id), float('inf')))
                if dist < min_dist:
                    min_dist = dist
                    nearest_medoid = medoid

            clusters[nearest_medoid].append(customer_id)

        # Step 3: Update medoids using equation (17)
        new_medoids = []
        for medoid in medoids:
            cluster_members = clusters[medoid]
            if not cluster_members:
                new_medoids.append(medoid)
                continue

            # Find customer in cluster that minimizes sum of distances to others
            min_sum = float('inf')
            best_medoid = medoid

            for candidate in cluster_members:
                dist_sum = sum(similarity_matrix.get((candidate, other),
                                                    similarity_matrix.get((other, candidate), 0.0))
                              for other in cluster_members if other != candidate)

                if dist_sum < min_sum:
                    min_sum = dist_sum
                    best_medoid = candidate

            new_medoids.append(best_medoid)

        # Check for convergence
        if set(new_medoids) == set(medoids):
            break

        medoids = new_medoids

    # Return final clusters with string keys
    result = {}
    for idx, medoid in enumerate(medoids):
        result[f"cluster_{idx}"] = clusters[medoid]

    return result


def fuzzy_c_medoids_clustering(customer_features: Dict[str, CustomerFeatures],
                               similarity_matrix: Dict[Tuple[str, str], float],
                               q: int, kappa: float = 2.0, epsilon: float = 0.001,
                               max_iterations: int = 100) -> Tuple[Dict[str, List[str]], np.ndarray]:
    """Fuzzy c-medoids clustering algorithm as described in Algorithm 2.

    Performs soft assignment of customers to clusters using membership degrees.

    Args:
        customer_features: Dict mapping customer_id to CustomerFeatures
        similarity_matrix: Precomputed symmetric STD distances
        q: Number of clusters
        kappa: Fuzziness parameter (κ). For κ ≃ 1, hard assignment. Default: 2.0
        epsilon: Convergence threshold (ϵ) for membership matrix changes
        max_iterations: Maximum number of iterations

    Returns:
        Tuple of:
        - Dict mapping cluster_id to list of customer_ids (hard assignment for routing)
        - Membership matrix U (n x q) where U[i,p] = µ_{i,V_p}
    """
    customer_ids = list(customer_features.keys())
    n = len(customer_ids)

    if q >= n:
        # Each customer in its own cluster
        clusters = {f"cluster_{i}": [cid] for i, cid in enumerate(customer_ids)}
        U = np.eye(n, q)
        return clusters, U

    # Step 1: Initialize membership matrix U^0 with random values
    # Constraints: Σ_p µ_{i,V_p} = 1 for all i (equation 20)
    U = np.random.rand(n, q)
    # Normalize rows to sum to 1
    U = U / U.sum(axis=1, keepdims=True)

    # Initialize medoids randomly
    medoid_indices = np.random.choice(n, q, replace=False)
    medoids = [customer_ids[i] for i in medoid_indices]

    # Iterative refinement
    for iteration in range(max_iterations):
        U_prev = U.copy()

        # Step 3: Calculate cluster feature vectors τ_p (weighted average of customer features)
        # τ_p = Σ_{i=1}^n µ_{i,V_p}^κ · τ_i
        cluster_features = []
        for p in range(q):
            # Weighted sum of customer features
            weighted_x = sum(U[i, p]**kappa * customer_features[customer_ids[i]].x
                           for i in range(n))
            weighted_y = sum(U[i, p]**kappa * customer_features[customer_ids[i]].y
                           for i in range(n))
            weighted_theta = sum(U[i, p]**kappa * customer_features[customer_ids[i]].theta
                               for i in range(n))
            weighted_e = sum(U[i, p]**kappa * customer_features[customer_ids[i]].e
                           for i in range(n))
            weighted_l = sum(U[i, p]**kappa * customer_features[customer_ids[i]].l
                           for i in range(n))
            weighted_s = sum(U[i, p]**kappa * customer_features[customer_ids[i]].s
                           for i in range(n))
            weighted_d = sum(U[i, p]**kappa * customer_features[customer_ids[i]].d
                           for i in range(n))

            # Normalize by sum of memberships
            membership_sum = sum(U[i, p]**kappa for i in range(n))
            if membership_sum > 0:
                cluster_features.append(CustomerFeatures(
                    customer_id=f"cluster_{p}_centroid",
                    x=weighted_x / membership_sum,
                    y=weighted_y / membership_sum,
                    theta=weighted_theta / membership_sum,
                    e=weighted_e / membership_sum,
                    l=weighted_l / membership_sum,
                    s=weighted_s / membership_sum,
                    d=weighted_d / membership_sum
                ))
            else:
                # Fallback to random customer
                cluster_features.append(customer_features[customer_ids[0]])

        # Step 4: Update medoids - select customer most similar to cluster feature vector
        # m_p = arg min_{i∈V_c} S^std(i, τ_p)
        new_medoids = []
        for p in range(q):
            min_dist = float('inf')
            best_medoid = medoids[p]

            for customer_id in customer_ids:
                # Calculate STD distance between customer and cluster centroid
                # Use simplified spatial distance as proxy since we don't have exact STD to centroid
                feat_i = customer_features[customer_id]
                feat_p = cluster_features[p]

                # Spatial distance component
                spatial_dist = calculate_euclidean_distance(feat_i.x, feat_i.y, feat_p.x, feat_p.y)

                # Temporal component (difference in time windows)
                temporal_dist = abs(feat_i.e - feat_p.e) + abs(feat_i.l - feat_p.l)

                # Demand component
                demand_dist = abs(feat_i.d - feat_p.d)

                # Combined distance (simplified STD)
                dist = spatial_dist + 0.1 * temporal_dist + 0.1 * demand_dist

                if dist < min_dist:
                    min_dist = dist
                    best_medoid = customer_id

            new_medoids.append(best_medoid)

        medoids = new_medoids

        # Step 5: Update membership degrees µ_{i,V_p} following equation (18)
        # µ_{i,V_p} = 1 / Σ_{g=1}^q (S^std(i,m_p) / S^std(i,m_g))^(2/(κ-1))
        for i, customer_id in enumerate(customer_ids):
            for p in range(q):
                # Get distance from customer i to medoid p
                dist_ip = similarity_matrix.get((customer_id, medoids[p]),
                                               similarity_matrix.get((medoids[p], customer_id), 1e-10))

                # Avoid division by zero
                if dist_ip < 1e-10:
                    dist_ip = 1e-10

                # Calculate denominator: sum over all clusters
                denominator = 0.0
                for g in range(q):
                    dist_ig = similarity_matrix.get((customer_id, medoids[g]),
                                                   similarity_matrix.get((medoids[g], customer_id), 1e-10))
                    if dist_ig < 1e-10:
                        dist_ig = 1e-10

                    # (S^std(i,m_p) / S^std(i,m_g))^(2/(κ-1))
                    exponent = 2.0 / (kappa - 1.0) if kappa != 1.0 else 2.0
                    denominator += (dist_ip / dist_ig) ** exponent

                # µ_{i,V_p} = 1 / denominator
                U[i, p] = 1.0 / denominator if denominator > 0 else 1.0 / q

        # Normalize rows to ensure Σ_p µ_{i,V_p} = 1 (equation 20)
        U = U / U.sum(axis=1, keepdims=True)

        # Check convergence: ||U^r - U^(r-1)|| < ε
        change = np.abs(U - U_prev).max()
        if change < epsilon:
            break

    # Convert soft assignment to hard assignment for routing phase
    # Assign each customer to cluster with highest membership (equation: p* = arg max_p µ_{i,V_p})
    clusters = {f"cluster_{p}": [] for p in range(q)}
    for i, customer_id in enumerate(customer_ids):
        best_cluster = np.argmax(U[i, :])
        clusters[f"cluster_{best_cluster}"].append(customer_id)

    return clusters, U


def agglomerative_clustering(customer_features: Dict[str, CustomerFeatures],
                            similarity_matrix: Dict[Tuple[str, str], float],
                            q: int, linkage: str = 'single') -> Dict[str, List[str]]:
    """Agglomerative hierarchical clustering as described in Algorithm 3.

    Bottom-up approach that iteratively merges most similar clusters.

    Args:
        customer_features: Dict mapping customer_id to CustomerFeatures
        similarity_matrix: Precomputed symmetric STD distances
        q: Number of clusters
        linkage: Linkage method ('single', 'complete', or 'average')

    Returns:
        Dict mapping cluster_id to list of customer_ids
    """
    customer_ids = list(customer_features.keys())
    n = len(customer_ids)

    if q >= n:
        return {f"cluster_{i}": [cid] for i, cid in enumerate(customer_ids)}

    # Initialize: each customer is its own cluster
    clusters = {i: [cid] for i, cid in enumerate(customer_ids)}

    # Iteratively merge clusters until we have q clusters
    while len(clusters) > q:
        # Find pair of clusters with minimum distance
        min_dist = float('inf')
        merge_pair = None

        cluster_ids = list(clusters.keys())
        for i in range(len(cluster_ids)):
            for j in range(i + 1, len(cluster_ids)):
                cid_i = cluster_ids[i]
                cid_j = cluster_ids[j]

                # Calculate cluster distance based on linkage method
                dist = calculate_cluster_distance(clusters[cid_i], clusters[cid_j],
                                                 similarity_matrix, linkage)

                if dist < min_dist:
                    min_dist = dist
                    merge_pair = (cid_i, cid_j)

        if merge_pair is None:
            break

        # Merge the two closest clusters
        cid_i, cid_j = merge_pair
        clusters[cid_i].extend(clusters[cid_j])
        del clusters[cid_j]

    # Return with string keys
    result = {}
    for idx, (_, members) in enumerate(clusters.items()):
        result[f"cluster_{idx}"] = members

    return result


def calculate_cluster_distance(cluster_i: List[str], cluster_j: List[str],
                               similarity_matrix: Dict[Tuple[str, str], float],
                               linkage: str) -> float:
    """Calculate distance between two clusters based on linkage method.

    Args:
        cluster_i: List of customer IDs in cluster i
        cluster_j: List of customer IDs in cluster j
        similarity_matrix: Precomputed symmetric STD distances
        linkage: 'single', 'complete', or 'average'

    Returns:
        Distance between clusters
    """
    distances = []
    for i in cluster_i:
        for j in cluster_j:
            dist = similarity_matrix.get((i, j), similarity_matrix.get((j, i), float('inf')))
            distances.append(dist)

    if not distances:
        return float('inf')

    if linkage == 'single':
        # Minimum distance (equation 24)
        return min(distances)
    elif linkage == 'complete':
        # Maximum distance (equation 25)
        return max(distances)
    elif linkage == 'average':
        # Average distance (equation 26)
        return sum(distances) / len(distances)
    else:
        raise ValueError(f"Unknown linkage method: {linkage}")



# ============================================================================
# Routing Phase: Solve Sub-VRPTWs
# ============================================================================

def calculate_order_weight_volume(env: LogisticsEnvironment, order_id: str) -> Tuple[float, float]:
    """Calculate total weight and volume for an order."""
    order = env.orders[order_id]
    total_weight = 0.0
    total_volume = 0.0

    for sku_id, quantity in order.requested_items.items():
        sku = env.skus[sku_id]
        total_weight += sku.weight * quantity
        total_volume += sku.volume * quantity

    return total_weight, total_volume


def allocate_orders_to_warehouses(env: LogisticsEnvironment, order_ids: List[str]) -> Dict[str, str]:
    """Allocate orders to warehouses based on inventory and distance."""
    order_allocations = {}

    for order_id in order_ids:
        order = env.orders[order_id]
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
            warehouse_node = env.nodes[warehouse.location.id]
            order_node = env.nodes[order.destination.id]
            distance = calculate_euclidean_distance(warehouse_node.lon, warehouse_node.lat,
                                                   order_node.lon, order_node.lat)

            if distance < best_score:
                best_score = distance
                best_warehouse = warehouse_id

        # Fallback: find closest warehouse with at least some SKUs
        if best_warehouse is None:
            for warehouse_id, warehouse in env.warehouses.items():
                has_some_skus = any(
                    warehouse.inventory.get(sku_id, 0) > 0
                    for sku_id in order.requested_items.keys()
                )

                if has_some_skus:
                    warehouse_node = env.nodes[warehouse.location.id]
                    order_node = env.nodes[order.destination.id]
                    distance = calculate_euclidean_distance(warehouse_node.lon, warehouse_node.lat,
                                                           order_node.lon, order_node.lat)

                    if distance < best_score:
                        best_score = distance
                        best_warehouse = warehouse_id

        if best_warehouse:
            order_allocations[order_id] = best_warehouse

    return order_allocations


def build_route_for_cluster(env: LogisticsEnvironment, cluster_orders: List[str],
                           warehouse_id: str, vehicle_id: str,
                           adjacency_list: Dict) -> Optional[Dict]:
    """Build a route for a vehicle to deliver orders in a cluster.

    Uses nearest-neighbor heuristic for ordering deliveries.
    """
    if not cluster_orders:
        return None

    vehicle = env.get_vehicle_by_id(vehicle_id)
    warehouse = env.warehouses[warehouse_id]
    warehouse_node = warehouse.location.id

    # Calculate total weight and volume needed
    total_weight = 0.0
    total_volume = 0.0
    items_to_pickup = defaultdict(int)

    for order_id in cluster_orders:
        order_weight, order_volume = calculate_order_weight_volume(env, order_id)
        total_weight += order_weight
        total_volume += order_volume

        order = env.orders[order_id]
        for sku_id, quantity in order.requested_items.items():
            items_to_pickup[sku_id] += quantity

    # Check if vehicle can handle the load
    if total_weight > vehicle.capacity_weight or total_volume > vehicle.capacity_volume:
        return None

    # Check if warehouse has all required items
    for sku_id, quantity in items_to_pickup.items():
        if warehouse.inventory.get(sku_id, 0) < quantity:
            return None

    # Build delivery sequence using nearest-neighbor
    delivery_sequence = []
    remaining_orders = cluster_orders.copy()
    current_node_id = warehouse_node

    while remaining_orders:
        nearest_order = None
        nearest_distance = float('inf')
        current_node_obj = env.nodes[current_node_id]

        for order_id in remaining_orders:
            order = env.orders[order_id]
            order_node_obj = env.nodes[order.destination.id]
            distance = calculate_euclidean_distance(current_node_obj.lon, current_node_obj.lat,
                                                   order_node_obj.lon, order_node_obj.lat)

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_order = order_id

        if nearest_order is None:
            return None

        delivery_sequence.append(nearest_order)
        remaining_orders.remove(nearest_order)
        current_node_id = env.orders[nearest_order].destination.id

    # Build route with pathfinding
    steps = []
    route_nodes = [warehouse_node]

    for order_id in delivery_sequence:
        order = env.orders[order_id]
        route_nodes.append(order.destination.id)

    route_nodes.append(warehouse_node)  # Return to warehouse

    # Build steps with pathfinding between consecutive nodes
    for i in range(len(route_nodes) - 1):
        start_node = route_nodes[i]
        end_node = route_nodes[i + 1]

        path = dijkstra_shortest_path(env,adjacency_list, start_node, end_node)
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
            if node_id == end_node and i < len(delivery_sequence):
                order_id = delivery_sequence[i]
                order = env.orders[order_id]
                deliveries = [
                    {'order_id': order_id, 'sku_id': sku_id, 'quantity': quantity}
                    for sku_id, quantity in order.requested_items.items()
                ]

            # Add step or merge with last step
            if not steps or steps[-1]['node_id'] != node_id:
                steps.append({
                    'node_id': node_id,
                    'pickups': pickups,
                    'deliveries': deliveries,
                    'unloads': unloads
                })
            elif pickups or deliveries or unloads:
                steps[-1]['pickups'].extend(pickups)
                steps[-1]['deliveries'].extend(deliveries)
                steps[-1]['unloads'].extend(unloads)

    return {
        'vehicle_id': vehicle_id,
        'steps': steps
    }



# ============================================================================
# Main DRI Solver
# ============================================================================

def dri_solver(env: LogisticsEnvironment, num_clusters: int = 5,
              clustering_method: str = 'k-medoids') -> Dict:
    """DRI (Decompose-Route-Improve) solver for VRPTW.

    Implements the three-phase approach:
    1. Decomposition: Cluster customers using STD similarity metric
    2. Routing: Solve sub-VRPTWs independently
    3. Improvement: Apply local search (simplified for initial implementation)

    Args:
        env: LogisticsEnvironment instance
        num_clusters: Number of clusters (q parameter)
        clustering_method: 'k-medoids', 'fuzzy-c-medoids', or 'agglomerative'

    Returns:
        Solution dict with routes
    """
    print(f"Starting DRI solver with {clustering_method} clustering...")

    # Get all orders
    order_ids = env.get_all_order_ids()
    if not order_ids:
        return {"routes": []}

    # Get road network for pathfinding
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # ========================================================================
    # Phase 1: Decomposition
    # ========================================================================
    print("Phase 1: Decomposition - Clustering customers...")

    # First, allocate orders to warehouses
    order_to_warehouse = allocate_orders_to_warehouses(env, order_ids)

    # Group orders by warehouse
    warehouse_orders = defaultdict(list)
    for order_id, warehouse_id in order_to_warehouse.items():
        warehouse_orders[warehouse_id].append(order_id)

    all_routes = []

    # Process each warehouse's orders separately
    for warehouse_id, wh_order_ids in warehouse_orders.items():
        if not wh_order_ids:
            continue

        print(f"  Processing {len(wh_order_ids)} orders for warehouse {warehouse_id}")

        warehouse = env.warehouses[warehouse_id]
        depot_node_id = warehouse.location.id

        # Extract customer features for this warehouse's orders
        customer_features = {}
        for order_id in wh_order_ids:
            customer_features[order_id] = extract_customer_features(env, order_id, depot_node_id)

        # Build similarity matrix using STD distance
        print("  Building similarity matrix...")
        similarity_matrix = {}

        # Get average vehicle capacity for normalization
        vehicles = warehouse.vehicles
        if vehicles:
            avg_capacity = sum(v.capacity_weight for v in vehicles) / len(vehicles)
        else:
            avg_capacity = 1000.0  # Default

        depot_time_window = 24.0 * 3600.0  # 24 hours in seconds

        for i in wh_order_ids:
            for j in wh_order_ids:
                if i == j:
                    similarity_matrix[(i, j)] = 0.0
                    continue

                if (i, j) in similarity_matrix or (j, i) in similarity_matrix:
                    continue

                feat_i = customer_features[i]
                feat_j = customer_features[j]

                # Get travel times
                node_i = env.orders[i].destination.id
                node_j = env.orders[j].destination.id
                travel_time_ij = get_travel_time(env, node_i, node_j)
                travel_time_ji = get_travel_time(env, node_j, node_i)

                # Calculate symmetric STD distance
                std_dist = calculate_symmetric_std_distance(
                    feat_i, feat_j, travel_time_ij, travel_time_ji,
                    avg_capacity, depot_time_window
                )

                similarity_matrix[(i, j)] = std_dist
                similarity_matrix[(j, i)] = std_dist

        # Perform clustering
        print(f"  Clustering into {min(num_clusters, len(wh_order_ids))} clusters...")

        membership_matrix = None  # For fuzzy c-medoids

        if len(wh_order_ids) <= num_clusters:
            # Each order in its own cluster
            clusters = {f"cluster_{i}": [order_id] for i, order_id in enumerate(wh_order_ids)}
        else:
            if clustering_method == 'k-medoids':
                clusters = k_medoids_clustering(customer_features, similarity_matrix, num_clusters)
            elif clustering_method == 'fuzzy-c-medoids':
                clusters, membership_matrix = fuzzy_c_medoids_clustering(
                    customer_features, similarity_matrix, num_clusters, kappa=2.0, epsilon=0.001
                )
            elif clustering_method == 'agglomerative':
                clusters = agglomerative_clustering(customer_features, similarity_matrix, num_clusters, linkage='single')
            else:
                raise ValueError(f"Unknown clustering method: {clustering_method}")

        print(f"  Created {len(clusters)} clusters")

        # ====================================================================
        # Phase 2: Routing
        # ====================================================================
        print("Phase 2: Routing - Solving sub-VRPTWs...")

        # Get available vehicles for this warehouse, sorted by capacity (largest first)
        available_vehicles = sorted(list(warehouse.vehicles),
                                   key=lambda v: v.capacity_weight, reverse=True)
        vehicle_idx = 0

        # Sort clusters by size (largest first) to prioritize big clusters
        sorted_clusters = sorted(clusters.items(), key=lambda x: len(x[1]), reverse=True)

        for cluster_id, cluster_order_ids in sorted_clusters:
            if not cluster_order_ids:
                continue

            print(f"    Building route for {cluster_id} with {len(cluster_order_ids)} orders")

            # Try to build routes for this cluster (may need multiple vehicles)
            remaining_orders = cluster_order_ids.copy()

            while remaining_orders:
                # Check if we have vehicles available
                if vehicle_idx >= len(available_vehicles):
                    print(f"    Warning: No more vehicles available, {len(remaining_orders)} orders unassigned")
                    break

                vehicle = available_vehicles[vehicle_idx]

                # Try to fit as many orders as possible in this vehicle
                # Start with all remaining orders, then reduce if needed
                for batch_size in range(len(remaining_orders), 0, -1):
                    batch_orders = remaining_orders[:batch_size]

                    route = build_route_for_cluster(env, batch_orders, warehouse_id,
                                                  vehicle.id, adjacency_list)

                    if route:
                        all_routes.append(route)
                        vehicle_idx += 1
                        # Remove assigned orders
                        remaining_orders = remaining_orders[batch_size:]
                        print(f"      Assigned {batch_size} orders to vehicle {vehicle.id}")
                        break
                else:
                    # Could not fit even a single order
                    print(f"    Warning: Could not build route for remaining {len(remaining_orders)} orders")
                    break

    # ========================================================================
    # Phase 3: Improvement (Simplified)
    # ========================================================================
    # For the initial implementation, we skip the local search improvement phase
    # This can be added later with inter-route and intra-route operators

    print(f"DRI solver complete: {len(all_routes)} total routes")

    # Validate solution
    assigned_orders = set()
    for route in all_routes:
        for step in route['steps']:
            for delivery in step['deliveries']:
                assigned_orders.add(delivery['order_id'])

    total_orders = len(order_ids)
    print(f"Assigned {len(assigned_orders)}/{total_orders} orders ({len(assigned_orders)*100//total_orders if total_orders > 0 else 0}%)")

    return {"routes": all_routes}


def my_solver(env: LogisticsEnvironment) -> Dict:
    """Main solver function for the Robin Logistics Environment.

    This is the entry point called by the dashboard and headless runners.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Solution dict with routes
    """
    # Use DRI solver with clustering
    # Available methods: 'k-medoids', 'fuzzy-c-medoids', 'agglomerative'
    # Fuzzy c-medoids often achieves better packing (100% assignment in tests)
    # but k-medoids is faster and more predictable

    # Adjust num_clusters based on available vehicles and problem size
    order_count = len(env.get_all_order_ids())

    # Count total available vehicles across all warehouses
    total_vehicles = sum(len(wh.vehicles) for wh in env.warehouses.values())

    # Heuristic: Create fewer clusters than vehicles to allow for better packing
    # Aim for 3-8 orders per cluster on average
    num_clusters = max(2, min(total_vehicles // 2, order_count // 6))

    print(f"Using {num_clusters} clusters for {order_count} orders with {total_vehicles} vehicles")

    # Use fuzzy c-medoids for better solution quality
    return dri_solver(env, num_clusters=num_clusters, clustering_method='fuzzy-c-medoids')


if __name__ == '__main__':
    env = LogisticsEnvironment()
    solution = my_solver(env)
    print(f"\nSolution generated with {len(solution['routes'])} routes")
