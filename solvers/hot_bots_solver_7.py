"""
Contestant solver for the Robin Logistics Environment.

Generates a valid solution using basic assignment and BFS-based routing.
"""
from robin_logistics import LogisticsEnvironment
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import heapq
import math
import numpy as np
from sklearn.cluster import KMeans
import logging


logger = logging.getLogger(__name__)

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



def collect_volume_constrained_clusters(root: Optional[BinaryTreeNode]) -> List[List[str]]:
    """Pure traversal that collects clusters satisfying the node's volume constraint.
    Returns a list of clusters (each a list of order_ids)."""
    clusters: List[List[str]] = []

    def dfs(node: Optional[BinaryTreeNode]):
        if node is None:
            return
        try:
            if node.vol_cbm_branch is not None and node.branch is not None:
                if node.vol_cbm_branch[0] <= node.volume_constraint:
                    clusters.append(node.branch[0])
                if node.vol_cbm_branch[1] <= node.volume_constraint:
                    clusters.append(node.branch[1])
        except (AttributeError, IndexError, TypeError):
            pass
        if node.left is None and node.right is None:
            return
        dfs(node.left)
        dfs(node.right)

    dfs(root)
    return clusters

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
    if len(order_ids) == 0:
        return []
    if len(order_ids) == 1:
        return [order_ids]

    # Build tree and collect clusters without global state
    root = BinaryTreeNode(order_ids, env, volume_constraint)
    clusters = collect_volume_constrained_clusters(root)

    # Ensure coverage: add any missing orders as singleton clusters
    covered = {oid for cluster in clusters for oid in cluster}
    missing = [oid for oid in order_ids if oid not in covered]
    for oid in missing:
        clusters.append([oid])

    return clusters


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




def node_distance(env, a_node_id: int, b_node_id: int) -> float:
    """Prefer road-network distance if available; fallback to Euclidean."""
    d = env.get_distance(a_node_id, b_node_id)
    if d is not None:
        return d
    a = env.nodes[a_node_id]
    b = env.nodes[b_node_id]
    return calculate_euclidean_distance(a, b)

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

            # Prefer road-network distance from warehouse to order destination
            distance = node_distance(env, warehouse.location.id, order.destination.id)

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
                    distance = node_distance(env, warehouse.location.id, order.destination.id)

                    if distance < best_score:
                        best_score = distance
                        best_warehouse = warehouse_id

        if best_warehouse:
            order_allocations[order_id] = best_warehouse

    return order_allocations


# ============================================================================
# Phase 2: Cluster Orders by Warehouse
# ============================================================================

def cluster_orders_by_warehouse_with_binary_tree(env, order_allocations: Dict[str, str],
                                                  volume_constraint: float = 2.8) -> Dict[str, List[List[str]]]:
    """Group orders by warehouse and apply binary tree K-Means clustering with adaptive constraints.

    This function implements intelligent adaptive volume constraints based on:
    - Maximum vehicle capacity at the warehouse
    - Average vehicle capacity
    - Average order volume
    - Number of available vehicles

    The adaptive approach creates appropriately-sized clusters that balance:
    - Spatial locality (from clustering)
    - Vehicle capacity utilization
    - Flexibility in vehicle assignment

    Args:
        env: LogisticsEnvironment instance
        order_allocations: Dict mapping order_id to warehouse_id
        volume_constraint: Default volume in m³ for a cluster (fallback value)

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

        # Get warehouse vehicle capacities
        vehicles = env.warehouses[warehouse_id].vehicles
        if not vehicles:
            # No vehicles available, use default constraint
            adaptive_constraint = volume_constraint
        else:
            # Calculate vehicle capacity statistics
            vehicle_volumes = [v.capacity_volume for v in vehicles]
            max_vol = max(vehicle_volumes)
            avg_vol = sum(vehicle_volumes) / len(vehicle_volumes)

            # Calculate average order volume for this warehouse
            total_order_vol = 0.0
            for oid in order_ids:
                _, vol = calculate_order_weight_volume(env, oid)
                total_order_vol += vol
            avg_order_vol = total_order_vol / len(order_ids) if order_ids else 0.0

            # Adaptive constraint logic:
            # 1. Start with 80% of average vehicle capacity (leaves headroom for packing)
            adaptive_constraint = avg_vol * 0.8

            # 2. If orders are very small (< 30% of constraint), use larger clusters
            #    This allows better vehicle utilization by packing more orders together
            if avg_order_vol < adaptive_constraint * 0.3:
                adaptive_constraint = avg_vol * 0.9
                logger.info(f"    {warehouse_id}: Small orders detected (avg {avg_order_vol:.2f} m³), "
                          f"using larger clusters ({adaptive_constraint:.2f} m³)")

            # 3. If orders are large (> 60% of constraint), use smaller clusters
            #    This provides more flexibility in assignment
            elif avg_order_vol > adaptive_constraint * 0.6:
                adaptive_constraint = avg_vol * 0.7
                logger.info(f"    {warehouse_id}: Large orders detected (avg {avg_order_vol:.2f} m³), "
                          f"using smaller clusters ({adaptive_constraint:.2f} m³)")

            # 4. Cap at maximum vehicle capacity (can't exceed what vehicles can carry)
            adaptive_constraint = min(adaptive_constraint, max_vol)

            # 5. Ensure minimum constraint (avoid too-small clusters)
            adaptive_constraint = max(adaptive_constraint, volume_constraint)

            logger.info(f"    {warehouse_id}: Adaptive volume constraint = {adaptive_constraint:.2f} m³ "
                      f"(max: {max_vol:.2f}, avg: {avg_vol:.2f}, avg_order: {avg_order_vol:.2f})")

        # Apply binary tree K-Means clustering with adaptive volume constraint
        clusters = binary_tree_kmeans_clustering(env, order_ids, volume_constraint=adaptive_constraint)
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

        for order_id in remaining_orders:
            order = env.orders[order_id]
            distance = node_distance(env, current_node_id, order.destination.id)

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


def assign_vehicles_to_orders_ffd(env, warehouse_id: str, order_ids: List[str],
                                  adjacency_list: Dict, vehicles: List,
                                  order_wv: Dict[str, Tuple[float, float]]) -> Tuple[List[Dict], List[str]]:
    """Phase 1: Assign vehicles using First-Fit Decreasing for optimal packing.

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        order_ids: List of order IDs to deliver
        adjacency_list: Road network adjacency list
        vehicles: List of vehicles to use for FFD
        order_wv: Precomputed order weight/volume dictionary

    Returns:
        Tuple of (routes created, remaining unassigned orders)
    """
    routes: List[Dict] = []
    remaining: List[str] = list(order_ids)

    for vehicle in vehicles:
        if not remaining:
            break

        current_weight = 0.0
        current_volume = 0.0
        vehicle_orders: List[str] = []

        # First-Fit Decreasing by volume - sort orders by volume descending
        for oid in sorted(remaining, key=lambda x: order_wv[x][1], reverse=True):
            w, v = order_wv[oid]
            # Skip orders that cannot fit in this vehicle at all
            if w > vehicle.capacity_weight or v > vehicle.capacity_volume:
                continue
            if current_weight + w <= vehicle.capacity_weight and current_volume + v <= vehicle.capacity_volume:
                vehicle_orders.append(oid)
                current_weight += w
                current_volume += v

        if vehicle_orders:
            route = build_route_for_orders(env, vehicle.id, vehicle_orders, warehouse_id, adjacency_list)
            if route:
                routes.append(route)
                assigned = set(vehicle_orders)
                remaining = [oid for oid in remaining if oid not in assigned]

    return routes, remaining


def assign_vehicles_to_orders_greedy(env, warehouse_id: str, order_ids: List[str],
                                     adjacency_list: Dict, vehicles: List,
                                     order_wv: Dict[str, Tuple[float, float]]) -> Tuple[List[Dict], List[str]]:
    """Phase 2: Assign vehicles using greedy sequential for remaining orders.

    This fallback strategy processes orders in their current sequence without
    sorting, which can help assign difficult orders that don't fit FFD patterns.

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        order_ids: List of order IDs to deliver
        adjacency_list: Road network adjacency list
        vehicles: List of vehicles to use for greedy assignment
        order_wv: Precomputed order weight/volume dictionary

    Returns:
        Tuple of (routes created, remaining unassigned orders)
    """
    routes: List[Dict] = []
    remaining: List[str] = list(order_ids)

    for vehicle in vehicles:
        if not remaining:
            break

        current_weight = 0.0
        current_volume = 0.0
        vehicle_orders: List[str] = []

        # Sequential greedy - process orders in current sequence (no sorting)
        for oid in remaining[:]:
            w, v = order_wv[oid]

            # Check if order fits in vehicle
            if (w <= vehicle.capacity_weight and v <= vehicle.capacity_volume and
                current_weight + w <= vehicle.capacity_weight and
                current_volume + v <= vehicle.capacity_volume):
                vehicle_orders.append(oid)
                current_weight += w
                current_volume += v

        if vehicle_orders:
            route = build_route_for_orders(env, vehicle.id, vehicle_orders, warehouse_id, adjacency_list)
            if route:
                routes.append(route)
                assigned = set(vehicle_orders)
                remaining = [oid for oid in remaining if oid not in assigned]

    return routes, remaining


def assign_vehicles_to_orders(env, warehouse_id: str, order_ids: List[str],
                              adjacency_list: Dict) -> List[Dict]:
    """Hybrid vehicle assignment combining FFD optimization with greedy fallback.

    This hybrid approach achieves both high fulfillment rates and efficient resource usage:
    - Phase 1: Use 80% of vehicles for FFD-based optimal packing (sort by volume DESC)
    - Phase 2: Use 20% of vehicles for greedy sequential assignment of leftover orders

    The FFD phase maximizes vehicle utilization, while the greedy fallback ensures
    difficult orders that don't fit optimal patterns still get assigned.

    Complexity: O(n log n) - precomputes weights/volumes once, sorts orders per vehicle

    Args:
        env: LogisticsEnvironment instance
        warehouse_id: Warehouse ID
        order_ids: List of order IDs to deliver
        adjacency_list: Road network adjacency list

    Returns:
        List of route dicts
    """
    routes: List[Dict] = []
    warehouse = env.warehouses[warehouse_id]
    available_vehicles = [v for v in warehouse.vehicles]

    # Sort vehicles by capacity (largest first) for better utilization
    available_vehicles.sort(key=lambda v: (v.capacity_weight, v.capacity_volume), reverse=True)

    remaining: List[str] = list(order_ids)
    if not remaining:
        return routes

    # Precompute order weight/volume once - O(n) instead of O(n²)
    order_wv: Dict[str, Tuple[float, float]] = {
        oid: calculate_order_weight_volume(env, oid) for oid in remaining
    }

    # Split vehicles: 80% for FFD, 20% for greedy fallback
    # Ensure at least 1 vehicle for each phase if we have multiple vehicles
    total_vehicles = len(available_vehicles)
    if total_vehicles <= 1:
        ffd_vehicle_count = total_vehicles
    else:
        ffd_vehicle_count = max(1, int(total_vehicles * 0.8))

    ffd_vehicles = available_vehicles[:ffd_vehicle_count]
    fallback_vehicles = available_vehicles[ffd_vehicle_count:]

    # PHASE 1: First-Fit Decreasing (Optimal Packing)
    logger.info(f"  Phase 1 (FFD): Using {len(ffd_vehicles)} vehicles for optimal packing")
    ffd_routes, remaining = assign_vehicles_to_orders_ffd(
        env, warehouse_id, remaining, adjacency_list, ffd_vehicles, order_wv
    )
    routes.extend(ffd_routes)
    logger.info(f"    FFD created {len(ffd_routes)} routes, {len(remaining)} orders remaining")

    # PHASE 2: Greedy Fallback (Maximize Fulfillment)
    if remaining and fallback_vehicles:
        logger.info(f"  Phase 2 (Greedy): Using {len(fallback_vehicles)} vehicles for fallback")
        greedy_routes, remaining = assign_vehicles_to_orders_greedy(
            env, warehouse_id, remaining, adjacency_list, fallback_vehicles, order_wv
        )
        routes.extend(greedy_routes)
        logger.info(f"    Greedy created {len(greedy_routes)} routes, {len(remaining)} orders remaining")

    # PHASE 3: Final attempt with any unused FFD vehicles
    # If we still have unassigned orders and some FFD vehicles weren't used,
    # try one more greedy pass with those vehicles
    if remaining:
        used_vehicle_ids = {r['vehicle_id'] for r in routes}
        unused_ffd_vehicles = [v for v in ffd_vehicles if v.id not in used_vehicle_ids]

        if unused_ffd_vehicles:
            logger.info(f"  Phase 3 (Final): Using {len(unused_ffd_vehicles)} unused vehicles")
            final_routes, remaining = assign_vehicles_to_orders_greedy(
                env, warehouse_id, remaining, adjacency_list, unused_ffd_vehicles, order_wv
            )
            routes.extend(final_routes)
            logger.info(f"    Final pass created {len(final_routes)} routes, {len(remaining)} orders remaining")

    if remaining:
        logger.warning(f"  WARNING: {len(remaining)} orders could not be assigned at {warehouse_id}")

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
    logger.info("Starting Binary Tree K-Means cluster solver...")

    # Get road network for pathfinding
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Phase 1: Allocate orders to warehouses
    logger.info("Phase 1: Allocating orders to warehouses...")
    order_allocations = allocate_orders_to_warehouses(env)
    logger.info(f"  Allocated {len(order_allocations)} orders to warehouses")

    # Phase 2: Apply Binary Tree K-Means clustering with volume constraints
    logger.info("Phase 2: Applying Binary Tree K-Means clustering...")
    warehouse_order_clusters = cluster_orders_by_warehouse_with_binary_tree(
        env, order_allocations, volume_constraint=2.8
    )

    total_clusters = sum(len(clusters) for clusters in warehouse_order_clusters.values())
    logger.info(f"  Created {total_clusters} volume-constrained clusters across {len(warehouse_order_clusters)} warehouses")
    for wh_id, clusters in warehouse_order_clusters.items():
        total_orders = sum(len(cluster) for cluster in clusters)
        logger.info(f"    {wh_id}: {len(clusters)} clusters with {total_orders} orders")

    # Phase 3: Build routes using cluster information
    logger.info("Phase 3: Building routes with cluster-aware assignment...")
    all_routes = []

    for warehouse_id, order_clusters in warehouse_order_clusters.items():
        logger.info(f"  Building routes for {warehouse_id} with {len(order_clusters)} clusters...")

        # Flatten all clusters into a single list while preserving cluster information
        # This allows vehicle assignment to pack orders efficiently while respecting spatial clustering
        all_orders = []
        for cluster in order_clusters:
            all_orders.extend(cluster)

        logger.info(f"    Total orders: {len(all_orders)}")

        # Assign vehicles to all orders (allows efficient packing across clusters)
        routes = assign_vehicles_to_orders(env, warehouse_id, all_orders, adjacency_list)
        all_routes.extend(routes)
        logger.info(f"    Created {len(routes)} routes")

    solution = {"routes": all_routes}
    logger.info(f"Binary Tree K-Means cluster solver complete: {len(all_routes)} total routes")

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
    logger.info(f"Solution generated with {len(solution['routes'])} routes")

