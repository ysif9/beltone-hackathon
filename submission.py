#!/usr/bin/env python3
"""
Consolidated VRP Solver - Single File Submission
Auto-generated from /solver directory

This file contains all the solver logic consolidated into a single file.
All relative imports have been resolved and duplicate imports removed.
"""

# Standard library imports
import functools
import heapq
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import permutations
from typing import Any, Dict, List, Optional, Tuple

# Third-party imports
import numpy as np
from robin_logistics import LogisticsEnvironment
from sklearn.cluster import KMeans, OPTICS
from sklearn.preprocessing import StandardScaler

# Global cache for order weight/volume calculations
_order_weight_volume_cache = {}



################################################################################
# CONFIG.PY
################################################################################



@dataclass
class SolverConfig:
    """Configuration for the unified modular solver."""

    # Initialization
    clustering_method: str = 'greedy'  # k-means, optics, binary-tree, greedy (from solver 21)
    num_clusters: int = 5
    use_std_distance: bool = True  # Use STD distance metric

    # Perturbation
    volume_constraint: float = 2.8  # m³ for binary tree clustering
    use_binary_tree: bool = True
    perturbation_strength: float = 0.3  # 0-1, how much to perturb

    # Improvement
    local_search_method: str = '2-opt'  # 2-opt, swap, relocate, all
    route_construction: str = 'hybrid'  # nn, optimal, hybrid, solver21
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

    # Solver 21 integration (inventory-aware sourcing)
    use_inventory_aware_sourcing: bool = True  # Use solver 21's smart sourcing
    inventory_penalty_weight: float = 1.0  # Weight for inventory penalty in sourcing
    use_first_visit_only: bool = True  # Only assign actions on first visit to node

    # Multi-strategy fallback
    use_multi_strategy_fallback: bool = True  # Try multiple strategies and pick best
    fallback_fulfillment_threshold: float = 0.80  # Legacy parameter (now triggers on <100%)
    max_fallback_strategies: int = 4  # Max number of strategies to try

    def __post_init__(self):
        """Adjust configuration based on problem characteristics."""
        pass


def get_solver_config(env: LogisticsEnvironment) -> SolverConfig:
    """Create solver configuration based on problem characteristics.

    ADAPTIVE STRATEGY: Prioritizes fulfillment to minimize penalty term in score formula:
    Score = Cost + Benchmark_Cost × (100 - Fulfillment%)

    The penalty for unfulfilled orders is typically much larger than route cost savings,
    so we aggressively optimize for 100% fulfillment first, then minimize cost.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        SolverConfig instance tuned for the problem
    """
    config = SolverConfig()

    # Adjust based on problem size
    order_count = len(env.get_all_order_ids())
    total_vehicles = sum(len(wh.vehicles) for wh in env.warehouses.values())

    # Calculate vehicle-to-order ratio to assess capacity constraints
    vehicle_order_ratio = total_vehicles / max(1, order_count)

    # ADAPTIVE STRATEGY: Choose approach based on scenario characteristics
    # High vehicle-to-order ratio: More flexibility, can optimize for cost
    # Low vehicle-to-order ratio: Tight capacity, must prioritize fulfillment

    if vehicle_order_ratio < 0.5:
        # TIGHT CAPACITY: Prioritize fulfillment aggressively
        print(f"  Adaptive strategy: TIGHT CAPACITY (ratio={vehicle_order_ratio:.2f})")
        print(f"  → Prioritizing fulfillment with aggressive multi-trip and rescue")
        config.clustering_method = 'greedy'  # Better for tight packing
        config.route_construction = 'solver21'  # Robust route construction
        config.rescue_phase_enabled = True  # Critical for fulfillment
        config.max_iterations = 3  # Quick iterations
        config.no_improvement_limit = 2
    elif order_count < 80:
        # SMALL-MEDIUM PROBLEM: Balance fulfillment and cost
        print(f"  Adaptive strategy: BALANCED (orders={order_count}, ratio={vehicle_order_ratio:.2f})")
        print(f"  → Balancing fulfillment and cost optimization")
        config.clustering_method = 'greedy'
        config.max_iterations = 5
        config.route_construction = 'solver21'
        config.no_improvement_limit = 2
    else:
        # LARGE PROBLEM: Use scalable methods, still prioritize fulfillment
        print(f"  Adaptive strategy: LARGE SCALE (orders={order_count})")
        print(f"  → Using scalable methods with fulfillment priority")
        config.clustering_method = 'optics'
        config.num_clusters = max(5, min(total_vehicles // 2, order_count // 8))
        config.max_iterations = 100
        config.time_limit_seconds = 60.0
        config.route_construction = 'hybrid'

    # Adjust local search based on problem size
    if order_count > 80:
        config.local_search_method = '2-opt'  # Faster for large problems
    else:
        config.local_search_method = 'all'  # Use all operators for small problems

    return config


def get_fallback_configs(env: LogisticsEnvironment, base_config: SolverConfig) -> List[SolverConfig]:
    """Generate alternative solver configurations for fallback strategies.

    Args:
        env: LogisticsEnvironment instance
        base_config: Base configuration

    Returns:
        List of alternative configurations to try
    """
    order_count = len(env.get_all_order_ids())
    total_vehicles = sum(len(wh.vehicles) for wh in env.warehouses.values())

    fallback_configs = []

    # Strategy 0: Use pure solver 21 logic (vehicle-centric greedy)
    # This is the most reliable fallback for problematic cases
    config0 = SolverConfig()
    config0.clustering_method = 'solver21_pure'  # Special flag to use solver 21 directly
    config0.route_construction = 'solver21'
    config0.max_iterations = 1  # Solver 21 doesn't iterate
    config0.no_improvement_limit = 1
    fallback_configs.append(config0)

    # Strategy 1: K-means clustering with solver21 route construction
    config1 = SolverConfig()
    config1.clustering_method = 'k-means'
    config1.num_clusters = max(3, min(total_vehicles // 2, order_count // 6))
    config1.route_construction = 'solver21'
    config1.max_iterations = 5
    config1.no_improvement_limit = 2
    config1.local_search_method = 'all' if order_count < 80 else '2-opt'
    fallback_configs.append(config1)

    # Strategy 2: Binary tree clustering with volume constraints
    config2 = SolverConfig()
    config2.clustering_method = 'binary-tree'
    config2.use_binary_tree = True
    config2.volume_constraint = 2.8
    config2.route_construction = 'solver21'
    config2.max_iterations = 5
    config2.no_improvement_limit = 2
    config2.local_search_method = 'all' if order_count < 80 else '2-opt'
    fallback_configs.append(config2)

    # Strategy 3: OPTICS clustering (density-based)
    config3 = SolverConfig()
    config3.clustering_method = 'optics'
    config3.route_construction = 'hybrid'
    config3.max_iterations = 10
    config3.no_improvement_limit = 3
    config3.local_search_method = '2-opt'
    fallback_configs.append(config3)

    # Strategy 4: Hybrid approach with optimal routing for small clusters
    config4 = SolverConfig()
    config4.clustering_method = 'k-means'
    config4.num_clusters = max(2, total_vehicles // 3)
    config4.route_construction = 'optimal'
    config4.max_route_size_for_optimal = 10  # More aggressive optimal routing
    config4.max_iterations = 5
    config4.no_improvement_limit = 2
    config4.local_search_method = 'all'
    fallback_configs.append(config4)

    return fallback_configs[:base_config.max_fallback_strategies + 1]  # +1 for solver21_pure




################################################################################
# UTILS.PY
################################################################################



def bfs(start_node: int, end_node: int, adjacency_list: Dict[int, List[int]]) -> Optional[List[int]]:
    """Finds the shortest path between two nodes using Breadth-First Search.

    Optimized version with early termination and efficient path reconstruction.
    """
    if start_node == end_node:
        return [start_node]

    queue = deque([start_node])
    visited = {start_node}
    parent_map = {start_node: None}

    while queue:
        current_node = queue.popleft()

        # Early termination when target is found
        if current_node == end_node:
            break

        # Explore neighbors
        for neighbor in adjacency_list.get(current_node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                parent_map[neighbor] = current_node
                queue.append(neighbor)

                # Early termination if we found the target
                if neighbor == end_node:
                    break

    if end_node not in parent_map:
        return None

    # Reconstruct path efficiently
    path = []
    current = end_node
    while current is not None:
        path.append(current)
        current = parent_map.get(current)
    path.reverse()

    return path


def construct_steps_from_waypoints(
        env: LogisticsEnvironment,
        tour_waypoints: List[int],
        pickups_by_node: Dict[int, List[Dict]],
        deliveries_by_node: Dict[int, List[Dict]],
        home_warehouse_node_id: int,
        adjacency_list: Dict[int, List[int]],
        last_pickup_node: Optional[int]
) -> Tuple[Optional[List[Dict]], float]:
    """
    Constructs the detailed 'steps' list from a sequence of high-level waypoints.

    This function understands the concept of a "pickup phase" and a "delivery phase".
    It will not schedule a delivery action until it has visited the designated
    `last_pickup_node` in the tour. This prevents "insufficient item" errors.
    """
    tour_sequence = [home_warehouse_node_id] + tour_waypoints + [home_warehouse_node_id]

    final_steps = []
    full_path_node_ids = []
    actions_assigned_nodes = set()

    # State flag: becomes True only after the last pickup waypoint has been reached.
    all_pickups_completed = (last_pickup_node is None)

    # Handle the very first step at the home warehouse
    start_node = tour_sequence[0]
    full_path_node_ids.append(start_node)

    p = pickups_by_node.get(start_node, [])
    # Deliveries at home warehouse are not expected, but handle defensively.
    d = deliveries_by_node.get(start_node, []) if all_pickups_completed else []

    if p or d:
        actions_assigned_nodes.add(start_node)
    final_steps.append({'node_id': start_node, 'pickups': p, 'deliveries': d, 'unloads': []})

    # Update state if home warehouse was the only/last pickup
    if not all_pickups_completed and start_node == last_pickup_node:
        all_pickups_completed = True

    for i in range(len(tour_sequence) - 1):
        start_node = tour_sequence[i]
        end_node = tour_sequence[i + 1]

        if start_node == end_node: continue

        path_segment = bfs(start_node, end_node, adjacency_list)
        if not path_segment: return None, float('inf')

        # Iterate through the path, skipping the first node (which was the end of the last segment)
        for node_id in path_segment[1:]:
            if full_path_node_ids and node_id == full_path_node_ids[-1]:
                continue

            full_path_node_ids.append(node_id)

            # Only assign actions if we haven't been to this node and performed actions before
            if node_id not in actions_assigned_nodes:
                p = pickups_by_node.get(node_id, [])
                d = deliveries_by_node.get(node_id, []) if all_pickups_completed else []

                if p or d:
                    actions_assigned_nodes.add(node_id)
                final_steps.append({'node_id': node_id, 'pickups': p, 'deliveries': d, 'unloads': []})
            else:
                # If we've already done actions here, it's just a pass-through node
                final_steps.append({'node_id': node_id, 'pickups': [], 'deliveries': [], 'unloads': []})

            # State Transition: Check if we have just completed the pickup phase
            if not all_pickups_completed and node_id == last_pickup_node:
                all_pickups_completed = True

    total_distance = env.get_route_distance(full_path_node_ids)
    return final_steps, total_distance




################################################################################
# SOLVER21.PY
################################################################################




def solver_21(env: LogisticsEnvironment) -> Dict:
    # --- 1. Initialization and Data Preparation ---
    solution = {"routes": []}
    unassigned_order_ids = set(env.get_all_order_ids())
    skus_data = {sku_id: env.skus[sku_id] for sku_id in env.skus}
    local_inventory = {wh.id: wh.inventory.copy() for wh in env.warehouses.values()}
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Pre-compute order details (weight, volume, requirements, node) for efficiency
    order_details = {}
    for oid in unassigned_order_ids:
        order = env.orders[oid]
        requirements = order.requested_items
        weight = sum(skus_data[s_id].weight * qty for s_id, qty in requirements.items())
        volume = sum(skus_data[s_id].volume * qty for s_id, qty in requirements.items())
        order_details[oid] = {'weight': weight, 'volume': volume, 'reqs': requirements, 'node': order.destination.id}

    # Distance cache for performance
    distance_cache = {}

    def get_cached_distance(start_node, end_node):
        """Get distance with caching for performance."""
        if start_node == end_node:
            return 0.0
        key = (start_node, end_node)
        if key not in distance_cache:
            # Use haversine for fast estimation
            start_obj = env.nodes[start_node]
            end_obj = env.nodes[end_node]
            distance_cache[key] = haversine_distance(start_obj.lat, start_obj.lon, end_obj.lat, end_obj.lon)
        return distance_cache[key]

    # --- PHASE 1: Main Assignment Loop (Clustering for Efficiency) ---
    for vehicle in sorted(env.get_all_vehicles(), key=lambda v: v.max_distance, reverse=True):
        if not unassigned_order_ids: break

        home_warehouse_node_id = env.get_vehicle_home_warehouse(vehicle.id)

        # --- 2. Greedy Clustering Heuristic ---
        best_seed_order_id = None
        sorted_potential_seeds = sorted(list(unassigned_order_ids),
                                        key=lambda oid: get_cached_distance(home_warehouse_node_id,
                                                                           order_details[oid]['node']))
        for oid in sorted_potential_seeds:
            if (vehicle.capacity_weight >= order_details[oid]['weight'] and vehicle.capacity_volume >=
                    order_details[oid]['volume']):
                best_seed_order_id = oid
                break
        if best_seed_order_id is None: continue

        orders_in_cluster = [best_seed_order_id]
        current_weight = order_details[best_seed_order_id]['weight']
        current_volume = order_details[best_seed_order_id]['volume']

        potential_orders_to_add = sorted(list(unassigned_order_ids - {best_seed_order_id}),
                                         key=lambda oid: get_cached_distance(order_details[best_seed_order_id]['node'],
                                                                            order_details[oid]['node']))
        for oid in potential_orders_to_add:
            order_data = order_details[oid]
            if (current_weight + order_data['weight'] <= vehicle.capacity_weight and current_volume + order_data[
                'volume'] <= vehicle.capacity_volume):
                orders_in_cluster.append(oid)
                current_weight += order_data['weight']
                current_volume += order_data['volume']

        # --- 3. Global Inventory-Aware Sourcing ---
        cluster_requirements = defaultdict(int)
        for oid in orders_in_cluster:
            for sku_id, qty in order_details[oid]['reqs'].items(): cluster_requirements[sku_id] += qty

        pickup_ops_by_wh_id = defaultdict(list)
        inventory_changes = []
        is_fulfillable = True
        seed_customer_node_id = order_details[best_seed_order_id]['node']

        for sku_id, needed_qty in cluster_requirements.items():
            candidate_whs = [wh_id for wh_id, inv in local_inventory.items() if inv.get(sku_id, 0) > 0]
            if not candidate_whs: is_fulfillable = False; break

            def sourcing_cost(wh_id, sku_id_to_source):
                wh_node = env.get_warehouse_by_id(wh_id).location.id
                distance = get_cached_distance(home_warehouse_node_id, wh_node) + get_cached_distance(wh_node, seed_customer_node_id)
                inventory = local_inventory[wh_id].get(sku_id_to_source, 0)
                penalty = 1.0 / (inventory + 0.1)
                return distance * (1 + penalty)

            candidate_whs.sort(key=lambda wh_id: sourcing_cost(wh_id, sku_id))

            qty_to_find = needed_qty
            for wh_id in candidate_whs:
                available_qty = local_inventory[wh_id].get(sku_id, 0)
                take_qty = min(qty_to_find, available_qty)
                if take_qty > 0:
                    pickup_ops_by_wh_id[wh_id].append({'warehouse_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                    inventory_changes.append({'wh_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                    local_inventory[wh_id][sku_id] -= take_qty
                    qty_to_find -= take_qty
                if qty_to_find == 0: break
            if qty_to_find > 0: is_fulfillable = False; break

        if not is_fulfillable:
            for change in inventory_changes: local_inventory[change['wh_id']][change['sku_id']] += change['quantity']
            continue

        # --- 4. Hybrid Optimal/Heuristic Tour Construction ---
        pickup_nodes = {env.get_warehouse_by_id(wh_id).location.id for wh_id in pickup_ops_by_wh_id}
        delivery_nodes = {order_details[oid]['node'] for oid in orders_in_cluster}

        tour_waypoints = []
        PERMUTATION_THRESHOLD = 7
        if 0 < len(pickup_nodes) + len(delivery_nodes) <= PERMUTATION_THRESHOLD:
            min_route_dist = float('inf')
            best_tour_config = (list(pickup_nodes), list(delivery_nodes))
            for p_perm in permutations(pickup_nodes):
                current_node, p_dist = home_warehouse_node_id, 0
                for node in p_perm:
                    p_dist += get_cached_distance(current_node, node)
                    current_node = node
                last_pickup_node = current_node
                for d_perm in permutations(delivery_nodes):
                    current_node, d_dist = last_pickup_node, 0
                    for node in d_perm:
                        d_dist += get_cached_distance(current_node, node)
                        current_node = node
                    total_dist = p_dist + d_dist + get_cached_distance(current_node, home_warehouse_node_id)
                    if total_dist < min_route_dist:
                        min_route_dist = total_dist
                        best_tour_config = (list(p_perm), list(d_perm))
            tour_waypoints = best_tour_config[0] + best_tour_config[1]
        else:
            unvisited_pickups = set(pickup_nodes)
            current_node = home_warehouse_node_id
            while unvisited_pickups:
                next_node = min(unvisited_pickups, key=lambda n: get_cached_distance(current_node, n))
                tour_waypoints.append(next_node)
                unvisited_pickups.remove(next_node)
                current_node = next_node
            unvisited_deliveries = set(delivery_nodes)
            while unvisited_deliveries:
                next_node = min(unvisited_deliveries, key=lambda n: get_cached_distance(current_node, n))
                tour_waypoints.append(next_node)
                unvisited_deliveries.remove(next_node)
                current_node = next_node

        # --- 5. Robust Route Finalization ---
        pickups_by_node = defaultdict(list)
        for wh_id, ops in pickup_ops_by_wh_id.items():
            node_id = env.get_warehouse_by_id(wh_id).location.id
            pickups_by_node[node_id].extend(ops)

        deliveries_by_node = defaultdict(list)
        for oid in orders_in_cluster:
            node_id = order_details[oid]['node']
            deliveries_by_node[node_id].extend(
                [{'order_id': oid, 'sku_id': s, 'quantity': q} for s, q in order_details[oid]['reqs'].items()])

        pickup_nodes_in_tour_order = [wp for wp in tour_waypoints if wp in pickup_nodes]
        last_pickup_node = pickup_nodes_in_tour_order[-1] if pickup_nodes_in_tour_order else None

        final_steps, total_distance = construct_steps_from_waypoints(
            env, tour_waypoints, pickups_by_node, deliveries_by_node,
            home_warehouse_node_id, adjacency_list, last_pickup_node
        )

        if final_steps and total_distance <= vehicle.max_distance:
            solution['routes'].append({'vehicle_id': vehicle.id, 'steps': final_steps})
            unassigned_order_ids -= set(orders_in_cluster)
        else:
            for change in inventory_changes: local_inventory[change['wh_id']][change['sku_id']] += change['quantity']

    # --- PHASE 2: Most Constrained First Rescue Phase ---
    if unassigned_order_ids:
        print(f"\n--- Entering Rescue Phase for {len(unassigned_order_ids)} orders ---")

        used_vehicle_ids = {route['vehicle_id'] for route in solution['routes']}
        available_vehicles = [v for v in env.get_all_vehicles() if v.id not in used_vehicle_ids]

        # --- Pre-computation Stage ---
        # Evaluate all possible (order, vehicle) pairings
        order_to_feasible_routes = defaultdict(list)

        print("Pre-computing all feasible (order, vehicle) pairings...")
        for order_id in list(unassigned_order_ids):  # Iterate on a copy
            order_data = order_details[order_id]

            for vehicle in available_vehicles:
                # 1. Check basic capacity
                if vehicle.capacity_weight < order_data['weight'] or vehicle.capacity_volume < order_data['volume']:
                    continue

                # 2. Sourcing Logic for this single order
                temp_inventory = {wh_id: inv.copy() for wh_id, inv in local_inventory.items()}
                home_warehouse_node_id = env.get_vehicle_home_warehouse(vehicle.id)
                delivery_node_id = order_data['node']

                pickup_ops_by_wh_id = defaultdict(list)
                inventory_changes = []
                is_fulfillable = True

                for sku_id, needed_qty in order_data['reqs'].items():
                    candidate_whs = [wh_id for wh_id, inv in temp_inventory.items() if inv.get(sku_id, 0) > 0]
                    if not candidate_whs: is_fulfillable = False; break

                    candidate_whs.sort(key=lambda wh_id: get_cached_distance(home_warehouse_node_id,
                                                                                            env.get_warehouse_by_id(wh_id).location.id))

                    qty_to_find = needed_qty
                    for wh_id in candidate_whs:
                        available_qty = temp_inventory[wh_id].get(sku_id, 0)
                        take_qty = min(qty_to_find, available_qty)
                        if take_qty > 0:
                            pickup_ops_by_wh_id[wh_id].append(
                                {'warehouse_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                            inventory_changes.append({'wh_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                            temp_inventory[wh_id][sku_id] -= take_qty
                            qty_to_find -= take_qty
                        if qty_to_find == 0: break
                    if qty_to_find > 0: is_fulfillable = False; break

                if not is_fulfillable: continue

                # 3. Simple Tour Construction: Home -> Pickups -> Delivery -> Home
                pickup_nodes = {env.get_warehouse_by_id(wh_id).location.id for wh_id in pickup_ops_by_wh_id}
                tour_waypoints = []
                unvisited_pickups = set(pickup_nodes)
                current_node = home_warehouse_node_id
                while unvisited_pickups:
                    next_node = min(unvisited_pickups, key=lambda n: get_cached_distance(current_node, n))
                    tour_waypoints.append(next_node)
                    unvisited_pickups.remove(next_node)
                    current_node = next_node
                tour_waypoints.append(delivery_node_id)

                # 4. Finalize route and check distance
                pickups_by_node = defaultdict(list)
                for wh_id, ops in pickup_ops_by_wh_id.items():
                    pickups_by_node[env.get_warehouse_by_id(wh_id).location.id].extend(ops)
                deliveries_by_node = {delivery_node_id: [{'order_id': order_id, 'sku_id': s, 'quantity': q} for s, q in
                                                         order_data['reqs'].items()]}

                pickup_nodes_in_tour_order = [wp for wp in tour_waypoints if wp in pickup_nodes]
                last_pickup_node_in_tour = pickup_nodes_in_tour_order[-1] if pickup_nodes_in_tour_order else None

                final_steps, total_distance = construct_steps_from_waypoints(
                    env, tour_waypoints, pickups_by_node, deliveries_by_node,
                    home_warehouse_node_id, adjacency_list, last_pickup_node_in_tour)

                # 5. If valid, store it as a feasible option
                if final_steps and total_distance <= vehicle.max_distance:
                    order_to_feasible_routes[order_id].append({
                        'vehicle_id': vehicle.id, 'steps': final_steps,
                        'distance': total_distance, 'inventory_changes': inventory_changes
                    })

        # --- Iterative Assignment Stage ---
        print("Assigning routes based on 'most constrained first' heuristic...")
        while True:
            # Filter out orders that have no feasible routes left
            orders_with_options = {
                oid: routes for oid, routes in order_to_feasible_routes.items()
                if routes and oid in unassigned_order_ids
            }
            if not orders_with_options: break  # No more possible assignments

            # 1. Identify the most constrained order
            most_constrained_order_id = min(orders_with_options.keys(), key=lambda oid: len(orders_with_options[oid]))

            # 2. Assign the best-fit vehicle (lowest distance) for that order
            best_route = min(orders_with_options[most_constrained_order_id], key=lambda route: route['distance'])
            assigned_vehicle_id = best_route['vehicle_id']

            # 3. Commit the assignment
            print(
                f"  > Assigning order {most_constrained_order_id} to vehicle {assigned_vehicle_id} (most constrained).")
            solution['routes'].append({'vehicle_id': assigned_vehicle_id, 'steps': best_route['steps']})
            unassigned_order_ids.remove(most_constrained_order_id)

            for change in best_route['inventory_changes']:
                local_inventory[change['wh_id']][change['sku_id']] -= change['quantity']

            # Remove the assigned vehicle from all other options
            for oid in list(order_to_feasible_routes.keys()):
                order_to_feasible_routes[oid] = [r for r in order_to_feasible_routes[oid] if
                                                 r['vehicle_id'] != assigned_vehicle_id]

            # Re-validate remaining routes against the new inventory state
            for oid in list(order_to_feasible_routes.keys()):
                valid_routes_after_update = []
                for route in order_to_feasible_routes[oid]:
                    is_still_possible = True
                    for change in route['inventory_changes']:
                        if local_inventory[change['wh_id']].get(change['sku_id'], 0) < change['quantity']:
                            is_still_possible = False;
                            break
                    if is_still_possible:
                        valid_routes_after_update.append(route)
                order_to_feasible_routes[oid] = valid_routes_after_update

        if unassigned_order_ids:
            print(f"  > Could not rescue {len(unassigned_order_ids)} orders due to constraints.")

        print("--- Rescue Phase Complete ---")

    return solution



################################################################################
# DISTANCE.PY
################################################################################


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate haversine distance between two geographic coordinates.

    Optimized version using the haversine formula directly.

    Args:
        lat1, lon1: First point coordinates
        lat2, lon2: Second point coordinates

    Returns:
        Distance in kilometers
    """
    R = 6371.0  # Earth radius in km

    # Convert to radians
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    # Haversine formula
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(max(0.0, min(1.0, a))))  # Clamp to avoid numerical errors

    return R * c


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


# Cache for order weight/volume calculations
_order_weight_volume_cache = {}


def calculate_order_weight_volume(env, order_id: str) -> Tuple[float, float]:
    """Calculate total weight and volume for an order with caching.

    Args:
        env: LogisticsEnvironment instance
        order_id: Order ID

    Returns:
        Tuple of (total_weight, total_volume)
    """
    # Check cache first
    if order_id in _order_weight_volume_cache:
        return _order_weight_volume_cache[order_id]

    order = env.orders[order_id]
    total_weight = 0.0
    total_volume = 0.0

    for sku_id, quantity in order.requested_items.items():
        sku = env.skus[sku_id]
        total_weight += sku.weight * quantity
        total_volume += sku.volume * quantity

    result = (total_weight, total_volume)
    _order_weight_volume_cache[order_id] = result
    return result


def inventory_aware_sourcing(env, cluster_requirements: Dict[str, int],
                             warehouse_id: str, seed_customer_node_id: int,
                             local_inventory: Dict[str, Dict[str, int]],
                             distance_cache: Dict) -> Tuple[bool, Dict[str, List[Dict]], List[Dict]]:
    """Smart inventory-aware sourcing from solver 21.

    This function sources SKUs from warehouses considering:
    1. Distance from home warehouse to source warehouse to customer
    2. Inventory levels (penalizes taking from low-stock warehouses)

    Args:
        env: LogisticsEnvironment instance
        cluster_requirements: Dict mapping sku_id to total quantity needed
        warehouse_id: Home warehouse ID
        seed_customer_node_id: Representative customer node for distance calculation
        local_inventory: Current inventory state (will be modified)
        distance_cache: Cache for distance calculations

    Returns:
        Tuple of (is_fulfillable, pickup_ops_by_wh_id, inventory_changes)
    """
    home_warehouse_node_id = env.warehouses[warehouse_id].location.id
    pickup_ops_by_wh_id = defaultdict(list)
    inventory_changes = []
    is_fulfillable = True

    def get_cached_distance(start_node, end_node):
        """Get distance from cache or calculate."""
        if start_node == end_node:
            return 0.0
        if (start_node, end_node) in distance_cache:
            return distance_cache[(start_node, end_node)]

        # Use haversine for estimation
        start_obj = env.nodes[start_node]
        end_obj = env.nodes[end_node]
        dist = haversine_distance(start_obj.lat, start_obj.lon,
                                  end_obj.lat, end_obj.lon)
        distance_cache[(start_node, end_node)] = dist
        return dist

    for sku_id, needed_qty in cluster_requirements.items():
        # Find warehouses with this SKU
        candidate_whs = [wh_id for wh_id, inv in local_inventory.items()
                         if inv.get(sku_id, 0) > 0]

        if not candidate_whs:
            is_fulfillable = False
            break

        # Sourcing cost function from solver 21
        def sourcing_cost(wh_id, sku_id_to_source):
            wh_node = env.warehouses[wh_id].location.id
            # Distance: home -> warehouse -> customer
            distance = (get_cached_distance(home_warehouse_node_id, wh_node) +
                        get_cached_distance(wh_node, seed_customer_node_id))
            # Inventory penalty: heavily penalize low stock
            inventory = local_inventory[wh_id].get(sku_id_to_source, 0)
            penalty = 1.0 / (inventory + 0.1)
            return distance * (1 + penalty)

        # Sort warehouses by sourcing cost
        candidate_whs.sort(key=lambda wh_id: sourcing_cost(wh_id, sku_id))

        # Greedily take from best warehouses
        qty_to_find = needed_qty
        for wh_id in candidate_whs:
            available_qty = local_inventory[wh_id].get(sku_id, 0)
            take_qty = min(qty_to_find, available_qty)

            if take_qty > 0:
                pickup_ops_by_wh_id[wh_id].append({
                    'warehouse_id': wh_id,
                    'sku_id': sku_id,
                    'quantity': take_qty
                })
                inventory_changes.append({
                    'wh_id': wh_id,
                    'sku_id': sku_id,
                    'quantity': take_qty
                })
                local_inventory[wh_id][sku_id] -= take_qty
                qty_to_find -= take_qty

            if qty_to_find == 0:
                break

        if qty_to_find > 0:
            is_fulfillable = False
            break

    return is_fulfillable, dict(pickup_ops_by_wh_id), inventory_changes



################################################################################
# INITILIZATION.PY
################################################################################


    calculate_order_weight_volume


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

    Enhanced version that:
    - Caches warehouse coordinates for performance
    - Tries to allocate ALL orders, even with partial inventory
    - Uses multi-warehouse sourcing when needed
    - Maximizes fulfillment by being more flexible

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Dict mapping order_id to warehouse_id
    """
    order_allocations = {}

    # Pre-compute warehouse coordinates
    warehouse_coords = {}
    for warehouse_id, warehouse in env.warehouses.items():
        wh_node = env.nodes[warehouse.location.id]
        warehouse_coords[warehouse_id] = (wh_node.lat, wh_node.lon)

    for order_id in env.get_all_order_ids():
        order = env.orders[order_id]
        order_node = env.nodes[order.destination.id]
        order_lat, order_lon = order_node.lat, order_node.lon

        best_warehouse = None
        best_score = float('inf')

        # Track warehouses with partial inventory
        partial_warehouses = []

        for warehouse_id, warehouse in env.warehouses.items():
            # Check if warehouse has FULL inventory
            has_full_inventory = True
            has_partial_inventory = False
            partial_count = 0

            for sku_id, qty in order.requested_items.items():
                stock = warehouse.inventory.get(sku_id, 0)
                if stock < qty:
                    has_full_inventory = False
                if stock > 0:
                    has_partial_inventory = True
                    partial_count += min(stock, qty)

            # Calculate distance using cached coordinates
            wh_lat, wh_lon = warehouse_coords[warehouse_id]
            distance = haversine_distance(wh_lat, wh_lon, order_lat, order_lon)

            if has_full_inventory:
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
            elif has_partial_inventory:
                # Track for fallback
                partial_warehouses.append((warehouse_id, distance, partial_count))

        # If no warehouse has full inventory, try the one with most partial inventory
        if not best_warehouse and partial_warehouses:
            # Sort by: most items available, then closest distance
            partial_warehouses.sort(key=lambda x: (-x[2], x[1]))
            best_warehouse = partial_warehouses[0][0]

        if best_warehouse:
            order_allocations[order_id] = best_warehouse
        else:
            # Final fallback: assign to closest warehouse with vehicles
            # This allows the solver to attempt multi-warehouse sourcing
            min_dist = float('inf')
            for warehouse_id, warehouse in env.warehouses.items():
                if warehouse.vehicles:
                    wh_lat, wh_lon = warehouse_coords[warehouse_id]
                    distance = haversine_distance(wh_lat, wh_lon, order_lat, order_lon)
                    if distance < min_dist:
                        min_dist = distance
                        best_warehouse = warehouse_id

            if best_warehouse:
                order_allocations[order_id] = best_warehouse

    return order_allocations


def solve_with_solver21_pure(env: LogisticsEnvironment) -> Dict[str, Any]:
    """Use pure solver 21 logic (vehicle-centric greedy clustering).

    This is imported from hot_bots_solver_21 and provides the most reliable
    fallback for difficult scenarios.

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Solution dict with routes
    """

    print("  Using pure Solver 21 logic (vehicle-centric greedy)...")
    solution_routes = solver_21(env)

    # Wrap in our solution format
    routes = solution_routes.get('routes', [])

    # Calculate metrics
    assigned_orders = set()
    for route in routes:
        for step in route['steps']:
            for delivery in step.get('deliveries', []):
                assigned_orders.add(delivery['order_id'])

    total_orders = len(env.get_all_order_ids())

    return {
        'routes': routes,
        'cost': calculate_solution_cost(env, routes) if routes else float('inf'),
        'fulfillment_rate': len(assigned_orders) / max(1, total_orders),
        'order_allocations': {oid: None for oid in env.get_all_order_ids()},  # Dummy
        'warehouse_orders': {},
        'warehouse_clusters': {}
    }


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

    # Special case: use pure solver 21 logic
    if config.clustering_method == 'solver21_pure':
        return solve_with_solver21_pure(env)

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



################################################################################
# CLUSTERING.PY
################################################################################




def perform_clustering(env, order_ids: List[str],
                       features: Dict[str, CustomerFeatures],
                       config: SolverConfig) -> Dict[str, List[str]]:
    """Perform clustering on orders.

    Optimized version using numpy array operations.

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs
        features: Dict of customer features
        config: Solver configuration

    Returns:
        Dict mapping cluster_id to list of order_ids
    """
    # Extract locations for clustering using numpy array construction
    locations_array = np.array([[features[oid].x, features[oid].y] for oid in order_ids])

    if config.clustering_method == 'greedy':
        # OPTIMIZED greedy proximity-based clustering
        # Creates compact clusters to minimize route distances
        clusters = {}
        remaining = set(order_ids)
        cluster_idx = 0

        # Pre-compute all order coordinates for efficiency
        order_coords = {}
        for oid in order_ids:
            order_node = env.orders[oid].destination.id
            order_obj = env.nodes[order_node]
            order_coords[oid] = (order_obj.lat, order_obj.lon)

        while remaining:
            # Pick the best seed: order closest to centroid of remaining orders
            if len(remaining) > 1:
                # Calculate centroid of remaining orders
                lats = [order_coords[oid][0] for oid in remaining]
                lons = [order_coords[oid][1] for oid in remaining]
                centroid_lat = sum(lats) / len(lats)
                centroid_lon = sum(lons) / len(lons)

                # Find order closest to centroid as seed
                min_dist = float('inf')
                seed_order = None
                for oid in remaining:
                    lat, lon = order_coords[oid]
                    dist = haversine_distance(centroid_lat, centroid_lon, lat, lon)
                    if dist < min_dist:
                        min_dist = dist
                        seed_order = oid
                remaining.remove(seed_order)
            else:
                seed_order = remaining.pop()

            cluster = [seed_order]
            seed_lat, seed_lon = order_coords[seed_order]

            # Find nearby orders using distance threshold for compact clusters
            if remaining:
                distances = []
                for oid in remaining:
                    lat, lon = order_coords[oid]
                    dist = haversine_distance(seed_lat, seed_lon, lat, lon)
                    distances.append((dist, oid))

                distances.sort()

                # Adaptive cluster size based on density
                # Smaller clusters in dense areas, larger in sparse areas
                avg_dist = sum(d[0] for d in distances[:min(5, len(distances))]) / min(5, len(distances))
                if avg_dist < 5.0:  # Dense area (km)
                    max_cluster_size = 8
                elif avg_dist < 15.0:  # Medium density
                    max_cluster_size = 10
                else:  # Sparse area
                    max_cluster_size = 12

                # Add nearby orders to cluster
                for dist, oid in distances[:max_cluster_size]:
                    if oid in remaining:
                        cluster.append(oid)
                        remaining.remove(oid)

            clusters[f"cluster_{cluster_idx}"] = cluster
            cluster_idx += 1

        return clusters

    elif config.clustering_method == 'k-means':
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



################################################################################
# PERTURBATION.PY
################################################################################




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
        """Perform K-Means clustering with k=2.

        Optimized version using numpy array operations.
        """
        # Build locations array efficiently
        locations = np.array([[self.env.nodes[self.env.orders[oid].destination.id].lat,
                               self.env.nodes[self.env.orders[oid].destination.id].lon]
                              for oid in order_ids])

        # Use random_state for variation across iterations
        kmeans = KMeans(n_clusters=2, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(locations)

        cluster_0 = [order_ids[i] for i in range(len(order_ids)) if labels[i] == 0]
        cluster_1 = [order_ids[i] for i in range(len(order_ids)) if labels[i] == 1]

        branch = [cluster_0, cluster_1]

        # Calculate volumes efficiently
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

        # For greedy clustering, don't perturb - it already works well
        # Perturbation can actually make things worse by breaking natural clusters
        if config.clustering_method == 'greedy':
            # Keep the same clusters
            clusters = solution['warehouse_clusters'].get(warehouse_id, {})
        elif config.use_binary_tree:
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


################################################################################
# CONSTRUCTION.PY
################################################################################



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


################################################################################
# OPTIMIZATION.PY
################################################################################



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


################################################################################
# IMPROVEMENT.PY
################################################################################


    haversine_distance, calculate_solution_cost, two_opt_optimization, optimal_route_small, \
    construct_route_steps_solver21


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

                # Try to fit as many orders as possible - OPTIMIZED PACKING
                batch = []
                batch_weight = 0.0
                batch_volume = 0.0

                # Cache vehicle capacities
                vehicle_cap_weight = vehicle.capacity_weight
                vehicle_cap_volume = vehicle.capacity_volume

                # Sort remaining orders by size (smallest first) for better bin packing
                remaining_with_size = []
                for order_id in remaining:
                    w, v = calculate_order_weight_volume(env, order_id)
                    remaining_with_size.append((order_id, w, v))

                # Try smallest orders first to maximize count
                remaining_with_size.sort(key=lambda x: (x[1] + x[2]))

                for order_id, w, v in remaining_with_size:
                    # Use <= to maximize capacity utilization
                    # Add small epsilon for floating point tolerance
                    if (batch_weight + w <= vehicle_cap_weight * 1.001 and
                            batch_volume + v <= vehicle_cap_volume * 1.001):
                        batch.append(order_id)
                        batch_weight += w
                        batch_volume += v

                if not batch:
                    vehicle_idx += 1
                    continue

                # Construct route for this batch
                if config.route_construction == 'solver21':
                    # Use solver 21's hybrid approach with first-visit-only construction
                    # Hybrid: optimal for small, NN for large
                    if len(batch) <= config.max_route_size_for_optimal:
                        ordered_batch = optimal_route_small(env, batch, warehouse_node)
                    else:
                        ordered_batch = nearest_neighbor_route(env, batch, warehouse_node,
                                                               adjacency_list)

                    # Use solver 21's robust route construction
                    route = construct_route_steps_solver21(env, vehicle.id, ordered_batch,
                                                           warehouse_id, adjacency_list)
                elif config.route_construction == 'optimal' and \
                        len(batch) <= config.max_route_size_for_optimal:
                    ordered_batch = optimal_route_small(env, batch, warehouse_node)
                    # Apply local search
                    if config.local_search_method in ['2-opt', 'all']:
                        ordered_batch = two_opt_optimization(env, ordered_batch, warehouse_node)
                    route = construct_route_steps(env, vehicle.id, ordered_batch,
                                                  warehouse_id, adjacency_list)
                elif config.route_construction == 'hybrid' and \
                        len(batch) <= config.max_route_size_for_optimal:
                    ordered_batch = optimal_route_small(env, batch, warehouse_node)
                    # Apply local search
                    if config.local_search_method in ['2-opt', 'all']:
                        ordered_batch = two_opt_optimization(env, ordered_batch, warehouse_node)
                    route = construct_route_steps(env, vehicle.id, ordered_batch,
                                                  warehouse_id, adjacency_list)
                else:
                    ordered_batch = nearest_neighbor_route(env, batch, warehouse_node,
                                                           adjacency_list)
                    # Apply local search
                    if config.local_search_method in ['2-opt', 'all']:
                        ordered_batch = two_opt_optimization(env, ordered_batch, warehouse_node)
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

    # Rescue phase for unassigned orders - ENHANCED with multi-trip support
    if config.rescue_phase_enabled:
        all_order_ids = set(solution['order_allocations'].keys())
        unassigned = all_order_ids - assigned_orders

        if unassigned:
            print(f"  Rescue phase: {len(unassigned)} unassigned orders")
            # Enable multi-trip to maximize fulfillment
            rescue_routes = rescue_phase(env, list(unassigned), adjacency_list, config,
                                        used_vehicles, enable_multi_trip=True)
            all_routes.extend(rescue_routes)
            for route in rescue_routes:
                for step in route['steps']:
                    for delivery in step['deliveries']:
                        assigned_orders.add(delivery['order_id'])

            # If still have unassigned, try single-order routes for critical fulfillment
            remaining_unassigned = all_order_ids - assigned_orders
            if remaining_unassigned:
                print(f"  Final rescue attempt: {len(remaining_unassigned)} still unassigned")
                final_rescue = rescue_single_orders(env, list(remaining_unassigned),
                                                    adjacency_list, config, used_vehicles)
                all_routes.extend(final_rescue)
                for route in final_rescue:
                    for step in route['steps']:
                        for delivery in step['deliveries']:
                            assigned_orders.add(delivery['order_id'])
                    # Mark vehicle as used
                    used_vehicles.add(route['vehicle_id'])

    # Update solution
    improved = solution.copy()
    improved['routes'] = all_routes
    improved['cost'] = calculate_solution_cost(env, all_routes)
    improved['fulfillment_rate'] = len(assigned_orders) / max(1, len(solution['order_allocations']))

    print(f"  Generated {len(all_routes)} routes, fulfillment: {improved['fulfillment_rate']:.1%}")

    return improved


# ============================================================================
# SECTION 11: RESCUE OPERATIONS
# ============================================================================
# Aggressive rescue operations for maximum fulfillment:
# - rescue_single_orders(): Creates dedicated single-order routes
# - rescue_phase(): Multi-trip rescue with up to 5 passes per vehicle
# These prioritize fulfillment over cost to minimize the penalty term.
# ============================================================================

def rescue_single_orders(env, unassigned_orders: List[str], adjacency_list: Dict,
                        config: SolverConfig, used_vehicles: set) -> List[Dict]:
    """Final rescue attempt: create single-order routes for critical fulfillment.

    This function tries to fulfill remaining orders by creating dedicated routes,
    even if it's not cost-optimal. Prioritizes fulfillment over cost.

    Args:
        env: LogisticsEnvironment instance
        unassigned_orders: List of unassigned order IDs
        adjacency_list: Road network
        config: Solver configuration
        used_vehicles: Set of already used vehicle IDs

    Returns:
        List of single-order rescue routes
    """
    rescue_routes = []

    for order_id in unassigned_orders:
        order = env.orders[order_id]
        w, v = calculate_order_weight_volume(env, order_id)

        # Find any UNUSED vehicle that can handle this order
        best_vehicle = None
        best_warehouse = None
        min_distance = float('inf')

        for warehouse_id, warehouse in env.warehouses.items():
            # Check if warehouse has inventory (or can source it)
            has_inventory = all(
                warehouse.inventory.get(sku_id, 0) >= qty
                for sku_id, qty in order.requested_items.items()
            )

            # Find an UNUSED vehicle that can handle this order
            for vehicle in warehouse.vehicles:
                # Skip if vehicle already used
                if vehicle.id in used_vehicles:
                    continue

                if vehicle.capacity_weight >= w and vehicle.capacity_volume >= v:
                    # Calculate distance
                    wh_node = env.nodes[warehouse.location.id]
                    order_node = env.nodes[order.destination.id]
                    distance = haversine_distance(wh_node.lat, wh_node.lon,
                                                 order_node.lat, order_node.lon)

                    # Prefer warehouses with inventory, but accept any if desperate
                    score = distance if has_inventory else distance + 1000

                    if score < min_distance:
                        min_distance = score
                        best_vehicle = vehicle
                        best_warehouse = warehouse_id

        if best_vehicle and best_warehouse:
            # Create single-order route
            warehouse = env.warehouses[best_warehouse]
            warehouse_node = warehouse.location.id

            route = construct_route_steps(env, best_vehicle.id, [order_id],
                                         best_warehouse, adjacency_list)
            if route:
                rescue_routes.append(route)
                used_vehicles.add(best_vehicle.id)  # Mark as used

    if rescue_routes:
        print(f"  Single-order rescue: created {len(rescue_routes)} dedicated routes")

    return rescue_routes


def rescue_phase(env, unassigned_orders: List[str], adjacency_list: Dict,
                 config: SolverConfig, used_vehicles: set, enable_multi_trip: bool = True) -> List[Dict]:
    """Rescue phase to assign leftover orders using best insertion.

    Enhanced version with multi-trip support to maximize fulfillment.

    Args:
        env: LogisticsEnvironment instance
        unassigned_orders: List of unassigned order IDs
        adjacency_list: Road network
        config: Solver configuration
        used_vehicles: Set of already used vehicle IDs (for single-trip tracking)
        enable_multi_trip: If True, allows vehicles to make multiple trips

    Returns:
        List of rescue routes
    """
    rescue_routes = []
    remaining = unassigned_orders.copy()

    # Track vehicle usage per trip for multi-trip support
    vehicle_trip_count = defaultdict(int)

    # Try each warehouse - multiple passes for multi-trip
    max_passes = 5 if enable_multi_trip else 1

    for pass_num in range(max_passes):
        if not remaining:
            break

        for warehouse_id, warehouse in env.warehouses.items():
            if not remaining:
                break

            warehouse_node = warehouse.location.id

            # For multi-trip: use all vehicles, for single-trip: only unused ones
            if enable_multi_trip:
                available_vehicles = warehouse.vehicles
            else:
                available_vehicles = [v for v in warehouse.vehicles if v.id not in used_vehicles]

            for vehicle in available_vehicles:
                if not remaining:
                    break

                # Try to fit orders
                batch = []
                batch_weight = 0.0
                batch_volume = 0.0

                # Cache vehicle capacities
                vehicle_cap_weight = vehicle.capacity_weight
                vehicle_cap_volume = vehicle.capacity_volume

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
                    # Use <= to maximize capacity utilization
                    # Add small epsilon for floating point tolerance
                    if (batch_weight + w <= vehicle_cap_weight * 1.001 and
                            batch_volume + v <= vehicle_cap_volume * 1.001):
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
                        vehicle_trip_count[vehicle.id] += 1
                        used_vehicles.add(vehicle.id)  # Mark vehicle as used
                        for order_id in batch:
                            if order_id in remaining:
                                remaining.remove(order_id)

    if enable_multi_trip and rescue_routes:
        print(f"  Multi-trip rescue: {len(rescue_routes)} routes created, "
              f"{len([v for v in vehicle_trip_count.values() if v > 1])} vehicles made multiple trips")

    return rescue_routes



################################################################################
# EVALUATION.PY
################################################################################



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


def evaluate_solution(env: LogisticsEnvironment, solution: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a solution and return metrics.

    Args:
        env: LogisticsEnvironment instance
        solution: Solution dict with routes (can have 'routes' key or be from solve_with_config)

    Returns:
        Dict with evaluation metrics including validity, cost, fulfillment
    """
    routes = solution.get('routes', [])

    # Validate solution
    is_valid, message, details = env.validate_solution_complete({'routes': routes})

    # Calculate metrics
    cost = solution.get('cost', float('inf'))
    fulfillment_rate = solution.get('fulfillment_rate', 0.0)
    orders_fulfilled = 0
    total_orders = len(env.get_all_order_ids())

    # If not already calculated, calculate now
    if is_valid and cost == float('inf'):
        cost = env.calculate_solution_cost({'routes': routes})

    if is_valid and fulfillment_rate == 0.0:
        fulfillment_summary = env.get_solution_fulfillment_summary({'routes': routes})
        fulfillment_rate = fulfillment_summary.get('fulfillment_rate', 0.0) / 100.0  # Convert to 0-1
        orders_fulfilled = fulfillment_summary.get('orders_fulfilled', 0)
    else:
        # Use pre-calculated values
        orders_fulfilled = int(fulfillment_rate * total_orders)

    return {
        'is_valid': is_valid,
        'validation_message': message,
        'cost': cost,
        'fulfillment_rate': fulfillment_rate,
        'orders_fulfilled': orders_fulfilled,
        'total_orders': total_orders,
        'num_routes': len(routes),
        'routes': routes
    }


def compare_solutions(solution1: Dict[str, Any], solution2: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two solutions and return the better one.

    Prioritizes:
    1. Valid solutions over invalid
    2. Higher fulfillment rate
    3. Lower cost (if fulfillment is equal)

    Args:
        solution1: First solution evaluation
        solution2: Second solution evaluation

    Returns:
        The better solution
    """
    # Invalid solutions are always worse
    if not solution1['is_valid'] and solution2['is_valid']:
        return solution2
    if solution1['is_valid'] and not solution2['is_valid']:
        return solution1
    if not solution1['is_valid'] and not solution2['is_valid']:
        # Both invalid, return the one with more routes (might be closer to valid)
        return solution1 if solution1['num_routes'] >= solution2['num_routes'] else solution2

    # Both valid - compare fulfillment first
    if solution1['fulfillment_rate'] > solution2['fulfillment_rate']:
        return solution1
    elif solution2['fulfillment_rate'] > solution1['fulfillment_rate']:
        return solution2
    else:
        # Same fulfillment - prefer lower cost
        return solution1 if solution1['cost'] <= solution2['cost'] else solution2



################################################################################
# SELECTION.PY
################################################################################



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




################################################################################
# MAIN.PY
################################################################################


    calculate_solution_cost, construct_route_steps, two_opt_optimization, perturb_solution, improve_solution, \
    select_solution, initialize_solution, SolverConfig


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


def solve_with_config(env: LogisticsEnvironment, config: SolverConfig,
                      strategy_name: str = "default") -> Dict[str, Any]:
    """Solve with a specific configuration.

    Args:
        env: LogisticsEnvironment instance
        config: Solver configuration
        strategy_name: Name of the strategy for logging

    Returns:
        Solution dict with routes and metadata
    """
    print(f"\n{'=' * 70}")
    print(f"STRATEGY: {strategy_name}")
    print(f"{'=' * 70}")
    print(f"  Clustering: {config.clustering_method}")
    print(f"  Route construction: {config.route_construction}")
    print(f"  Max iterations: {config.max_iterations}")

    start_time = time.time()

    # Phase 1: Initialize
    solution = initialize_solution(env, config)

    # Special case: solver21_pure returns complete solution, skip improvement loop
    if config.clustering_method == 'solver21_pure':
        elapsed = time.time() - start_time
        print(f"\n  Strategy complete in {elapsed:.2f}s")
        print(f"  Cost: {solution['cost']:.2f}")
        print(f"  Fulfillment: {solution['fulfillment_rate']:.1%}")
        print(f"  Routes: {len(solution['routes'])}")

        return {
            'is_valid': True,  # Assume valid, will be checked later
            'validation_message': '',
            'cost': solution['cost'],
            'fulfillment_rate': solution['fulfillment_rate'],
            'orders_fulfilled': int(solution['fulfillment_rate'] * len(env.get_all_order_ids())),
            'total_orders': len(env.get_all_order_ids()),
            'num_routes': len(solution['routes']),
            'routes': solution['routes']
        }

    # Phase 3: Improve initial solution (skip perturbation for first iteration)
    solution = improve_solution(solution, env, config)

    best_solution = solution.copy()
    no_improvement_count = 0

    # Iterative improvement loop
    for iteration in range(1, config.max_iterations):
        # Phase 2: Perturb (pass iteration for randomization)
        candidate = perturb_solution(solution, env, config, iteration)

        # Phase 3: Improve
        candidate = improve_solution(candidate, env, config)

        # Phase 4: Select between current solution and candidate
        solution = select_solution(solution, candidate, config)

        # Update best solution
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
        # Check if current solution is better than best
        elif is_better(solution, best_solution):
            best_solution = solution.copy()
            improved = True

        if improved:
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Check stopping criteria
        if should_stop(iteration, best_solution, no_improvement_count,
                       start_time, config):
            break

    elapsed = time.time() - start_time

    print(f"\n  Strategy complete in {elapsed:.2f}s")
    print(f"  Cost: {best_solution['cost']:.2f}")
    print(f"  Fulfillment: {best_solution['fulfillment_rate']:.1%}")
    print(f"  Routes: {len(best_solution['routes'])}")

    return {
        'routes': best_solution['routes'],
        'cost': best_solution['cost'],
        'fulfillment_rate': best_solution['fulfillment_rate'],
        'strategy_name': strategy_name,
        'elapsed_time': elapsed
    }


def post_optimize_cost(env: LogisticsEnvironment, solution: Dict[str, Any]) -> Dict[str, Any]:
    """Post-optimization to reduce cost while maintaining 100% fulfillment.

    Applies aggressive 2-opt to all routes to minimize total distance.

    Args:
        env: LogisticsEnvironment instance
        solution: Current solution with 100% fulfillment

    Returns:
        Optimized solution
    """
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    optimized_routes = []

    for route in solution['routes']:
        # Extract order IDs from route
        order_ids = []
        for step in route['steps']:
            for delivery in step['deliveries']:
                if delivery['order_id'] not in order_ids:
                    order_ids.append(delivery['order_id'])

        if len(order_ids) < 2:
            # Can't optimize single-order routes
            optimized_routes.append(route)
            continue

        # Get warehouse and vehicle info
        vehicle_id = route['vehicle_id']
        vehicle = env.get_vehicle_by_id(vehicle_id)

        # Find warehouse ID by checking which warehouse has this vehicle
        warehouse_id = None
        warehouse_node = None
        for wh_id, wh in env.warehouses.items():
            if any(v.id == vehicle_id for v in wh.vehicles):
                warehouse_id = wh_id
                warehouse_node = wh.location.id
                break

        if not warehouse_id:
            # Can't find warehouse, keep original route
            optimized_routes.append(route)
            continue

        # Apply 2-opt optimization to order sequence
        optimized_order_ids = two_opt_optimization(env, order_ids, warehouse_node)

        # Reconstruct route with optimized sequence
        optimized_route = construct_route_steps(env, vehicle_id, optimized_order_ids,
                                                warehouse_id, adjacency_list)

        if optimized_route:
            optimized_routes.append(optimized_route)
        else:
            # If optimization failed, keep original
            optimized_routes.append(route)

    # Return optimized solution
    return {
        'routes': optimized_routes,
        'cost': calculate_solution_cost(env, optimized_routes),
        'fulfillment_rate': solution['fulfillment_rate']
    }


def my_solver(env: LogisticsEnvironment) -> Dict:
    """Main solver implementing the unified modular metaheuristic framework.

    This solver combines the best approaches from all existing solvers:
    - STD distance metrics and clustering from DRI solvers (10, 11)
    - Binary Tree K-Means with volume constraints from solvers (5, 7, 18)
    - 2-opt local search from hybrid solvers (26, 27)
    - **INTEGRATED: hot_bots_solver_21 core algorithms** (PRIMARY)
      * Inventory-aware sourcing with low-stock penalties
      * Greedy proximity-based clustering
      * First-visit-only route construction (prevents loop errors)
      * Hybrid optimal/NN routing
    - **Multi-strategy fallback mechanism** for robustness
    - Adaptive configuration based on problem size

    Framework phases:
    1. INITIALIZATION: Warehouse allocation, feature extraction, clustering
    2. PERTURBATION: Cluster refinement, volume-constrained splitting
    3. IMPROVEMENT: Route construction, local search, vehicle packing
    4. SELECTION: Solution evaluation, acceptance criteria
    5. STOPPING: Max iterations, time limit, no improvement counter
    6. FALLBACK: Try alternative strategies if primary fails or underperforms

    Args:
        env: LogisticsEnvironment instance

    Returns:
        Solution dict with routes
    """
    # Clear caches for fresh run
    global _order_weight_volume_cache
    _order_weight_volume_cache.clear()

    print("=" * 70)
    print("UNIFIED MODULAR VRP SOLVER (with Multi-Strategy Fallback)")
    print("=" * 70)

    overall_start_time = time.time()

    # Get adaptive configuration
    base_config = get_solver_config(env)

    print(f"\nBase Configuration:")
    print(f"  Clustering: {base_config.clustering_method}")
    print(f"  Route construction: {base_config.route_construction}")
    print(f"  Multi-strategy fallback: {base_config.use_multi_strategy_fallback}")
    if base_config.use_multi_strategy_fallback:
        print(f"  Fallback trigger: Any solution with <100% fulfillment or invalid")

    # Try primary strategy
    primary_solution = solve_with_config(env, base_config, "Primary (Solver 21 Greedy)")
    primary_eval = evaluate_solution(env, primary_solution)

    best_solution = primary_eval
    best_strategy = "Primary (Solver 21 Greedy)"

    # Check if we need fallback strategies
    need_fallback = False
    if base_config.use_multi_strategy_fallback:
        if not primary_eval['is_valid']:
            print(f"\n⚠️  Primary strategy produced INVALID solution!")
            print(f"   Validation: {primary_eval['validation_message']}")
            need_fallback = True
        elif primary_eval['fulfillment_rate'] < 1.0:
            # Trigger fallback for any non-perfect solution to try to achieve 100%
            print(f"\n⚠️  Primary strategy fulfillment ({primary_eval['fulfillment_rate']:.1%}) "
                  f"is not perfect (100%)")
            print(f"   Attempting fallback strategies to find better solution...")
            need_fallback = True

    # Try fallback strategies if needed
    if need_fallback:
        print(f"\n{'=' * 70}")
        print("ACTIVATING FALLBACK STRATEGIES")
        print(f"{'=' * 70}")

        fallback_configs = get_fallback_configs(env, base_config)
        strategy_names = [
            "Fallback 1 (Solver21 Pure)",
            "Fallback 2 (K-means + Solver21)",
            "Fallback 3 (Binary Tree + Solver21)",
            "Fallback 4 (OPTICS + Hybrid)",
            "Fallback 5 (K-means + Optimal)"
        ]

        for i, (config, name) in enumerate(zip(fallback_configs, strategy_names)):
            try:
                fallback_solution = solve_with_config(env, config, name)
                fallback_eval = evaluate_solution(env, fallback_solution)

                # Compare with best so far
                if compare_solutions(fallback_eval, best_solution) == fallback_eval:
                    best_solution = fallback_eval
                    best_strategy = name
                    print(f"\n✓ New best solution from {name}!")

                    # If we found a perfect solution, stop trying
                    if fallback_eval['is_valid'] and fallback_eval['fulfillment_rate'] >= 1.0:
                        print(f"  Perfect solution found, stopping fallback search.")
                        break
            except Exception as e:
                print(f"\n✗ Strategy {name} failed with error: {e}")
                continue

    # POST-OPTIMIZATION: If we have 100% fulfillment, try to reduce cost
    if best_solution['is_valid'] and best_solution['fulfillment_rate'] >= 1.0:
        print()
        print("=" * 70)
        print("POST-OPTIMIZATION: 100% Fulfillment Achieved")
        print("=" * 70)
        print("Attempting cost reduction while maintaining fulfillment...")

        # Try to consolidate routes or apply more aggressive 2-opt
        optimized_solution = post_optimize_cost(env, best_solution)
        optimized_eval = evaluate_solution(env, optimized_solution)

        # Only accept if it maintains 100% fulfillment and reduces cost
        if (optimized_eval['is_valid'] and
            optimized_eval['fulfillment_rate'] >= 1.0 and
            optimized_eval['cost'] < best_solution['cost']):
            cost_savings = best_solution['cost'] - optimized_eval['cost']
            print(f"✓ Cost reduced by {cost_savings:.2f} ({cost_savings/best_solution['cost']*100:.1f}%)")
            best_solution = optimized_eval
        else:
            print("  No cost improvement found while maintaining 100% fulfillment")

    # Print final summary
    elapsed = time.time() - overall_start_time

    print()
    print("=" * 70)
    print("SOLVER COMPLETE")
    print("=" * 70)
    print(f"Best strategy: {best_strategy}")
    print(f"Total time: {elapsed:.2f}s")
    print(f"Solution valid: {best_solution['is_valid']}")
    if best_solution['is_valid']:
        print(f"Cost: {best_solution['cost']:.2f}")
        print(f"Fulfillment: {best_solution['fulfillment_rate']:.1%}")
        print(f"Orders fulfilled: {best_solution['orders_fulfilled']}/{best_solution['total_orders']}")

        # Calculate estimated scenario score (assuming benchmark cost ~= our cost)
        # This is just an estimate for debugging
        if best_solution['fulfillment_rate'] < 1.0:
            penalty = best_solution['cost'] * (100 - best_solution['fulfillment_rate'] * 100)
            estimated_score = best_solution['cost'] + penalty
            print(f"Estimated penalty: {penalty:.2f}")
            print(f"Estimated scenario score: {estimated_score:.2f}")
    else:
        print(f"Validation message: {best_solution['validation_message']}")
    print(f"Routes: {best_solution['num_routes']}")
    print("=" * 70)

    return {"routes": best_solution['routes']}

