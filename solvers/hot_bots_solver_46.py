#!/usr/bin/env python3
"""
THE WORKING SOLVER.

This script implements a robust clustering-based solver with:
1.  Smarter Sourcing: Chooses warehouses that are "on the way" and penalizes taking from
    low-stock warehouses to preserve inventory.
2.  Smarter Clustering: Groups nearby orders for a single vehicle.
3.  Correct Pathfinding: Uses BFS for all distance calculations.
4.  Smarter Routing: A hybrid approach using optimal permutations for small tours
    and a high-quality Cheapest Insertion heuristic for larger ones.
5.  Two-Phase Solving: A primary clustering phase for efficiency, followed by a
    robust "rescue phase" that uses a "Most Constrained First" heuristic with
    connectivity-aware sourcing to handle complex orders and partitioned networks.
6.  Post-Processing Improvement: An iterative phase that uses "relocate" moves
    to shift orders between routes, fixing suboptimal initial assignments and reducing cost.
"""
from robin_logistics import LogisticsEnvironment
from typing import Dict, List, Optional, Tuple, Any
from collections import deque, defaultdict
from itertools import permutations
import copy

# --- Global Helper Functions ---

def bfs(start_node: int, end_node: int, adjacency_list: Dict[int, List[int]]) -> Optional[List[int]]:
    """Finds the shortest path between two nodes using Breadth-First Search."""
    if start_node == end_node: return [start_node]
    queue = deque([start_node])
    visited = {start_node}
    parent_map = {start_node: None}
    while queue:
        current_node = queue.popleft()
        if current_node == end_node: break
        for neighbor in adjacency_list.get(current_node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                parent_map[neighbor] = current_node
                queue.append(neighbor)
    if end_node not in parent_map: return None
    path = []
    current = end_node
    while current is not None:
        path.append(current)
        current = parent_map.get(current)
    return path[::-1]

def find_reachable_nodes(start_node: int, adjacency_list: Dict[int, List[int]]) -> set:
    """Performs a BFS to find all nodes reachable from a start node (i.e., its connected component)."""
    if start_node not in adjacency_list:
        return {start_node}
    q = deque([start_node])
    visited = {start_node}
    while q:
        curr = q.popleft()
        for neighbor in adjacency_list.get(curr, []):
            if neighbor not in visited:
                visited.add(neighbor)
                q.append(neighbor)
    return visited

def debug_route(env, route_data):
    """
    A utility function to simulate a route's execution and print state at each step.
    This helps find exactly where an error like "insufficient items" occurs.
    """
    vehicle_id = route_data['vehicle_id']
    steps = route_data['steps']
    vehicle = env.get_vehicle_by_id(vehicle_id)
    
    current_load = defaultdict(int)
    current_weight = 0
    current_volume = 0
    
    print(f"\n--- DEBUGGING ROUTE FOR {vehicle_id} ---")
    print(f"Initial Capacity: Weight={vehicle.capacity_weight}, Volume={vehicle.capacity_volume}")

    for i, step in enumerate(steps):
        print(f"\nStep {i}: Node {step['node_id']}")
        
        # --- Handle Pickups ---
        if step.get('pickups'):
            for pickup in step['pickups']:
                sku_id = pickup['sku_id']
                qty = pickup['quantity']
                sku = env.skus[sku_id]
                
                current_load[sku_id] += qty
                current_weight += sku.weight * qty
                current_volume += sku.volume * qty
                print(f"  + PICKUP: {qty} of {sku_id}. New load: {dict(current_load)}")
        
        # --- Check Capacity after Pickups ---
        if current_weight > vehicle.capacity_weight or current_volume > vehicle.capacity_volume:
            print(f"  !!! ERROR: Capacity Exceeded at Step {i}!")
            print(f"  Current: W={current_weight:.2f}, V={current_volume:.2f}")
            print(f"  Max:     W={vehicle.capacity_weight}, V={vehicle.capacity_volume}")
            return

        # --- Handle Deliveries ---
        if step.get('deliveries'):
            for delivery in step['deliveries']:
                sku_id = delivery['sku_id']
                qty = delivery['quantity']
                sku = env.skus[sku_id]
                
                print(f"  - DELIVERY: Attempting to deliver {qty} of {sku_id}")
                if current_load[sku_id] < qty:
                    print(f"  !!! ERROR: Insufficient {sku_id} on vehicle at Step {i}!")
                    print(f"      Need {qty}, Have {current_load[sku_id]}")
                    return # Stop debugging on first error
                
                current_load[sku_id] -= qty
                current_weight -= sku.weight * qty
                current_volume -= sku.volume * qty
                print(f"      Success. New load: {dict(current_load)}")

    print("\n--- DEBUGGING COMPLETE: Route seems logically sound based on simulation. ---")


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
    Constructs the detailed 'steps' list from a sequence of waypoints.
    This robust version separates path generation from action assignment to prevent errors.
    """
    # 1. Build the complete, node-by-node travel path first.
    full_path = [home_warehouse_node_id]
    # The sequence of designated stops where actions might occur.
    tour_sequence = [home_warehouse_node_id] + tour_waypoints + [home_warehouse_node_id]

    for i in range(len(tour_sequence) - 1):
        start_node = tour_sequence[i]
        end_node = tour_sequence[i+1]
        if start_node == end_node:
            continue
        
        path_segment = bfs(start_node, end_node, adjacency_list)
        if not path_segment:
            return None, float('inf')
        
        # Append all nodes from the segment except the start node, as it's already in the path.
        full_path.extend(path_segment[1:])

    # 2. Prepare action queues to be consumed. This prevents assigning the same action twice.
    pickups_to_assign = defaultdict(deque, {k: deque(v) for k, v in pickups_by_node.items()})
    deliveries_to_assign = defaultdict(deque, {k: deque(v) for k, v in deliveries_by_node.items()})
    
    # A set of nodes that are designated stops, not just pass-throughs.
    stop_nodes = set(tour_waypoints) | {home_warehouse_node_id}

    final_steps = []
    all_pickups_completed = (last_pickup_node is None)

    # 3. Iterate through the generated path and build the steps, assigning actions at stops.
    for node_id in full_path:
        # State transition: check if the vehicle's location means the pickup phase is over.
        if not all_pickups_completed and node_id == last_pickup_node:
            all_pickups_completed = True
        
        p, d = [], []
        
        # An action occurs only if this node is a designated stop AND there are actions left for it.
        if node_id in stop_nodes:
            # The current planner design implies all actions for a node are done in one visit.
            # Pop all remaining actions for this node_id.
            if node_id in pickups_to_assign:
                p = list(pickups_to_assign.pop(node_id))

            if all_pickups_completed:
                if node_id in deliveries_to_assign:
                    d = list(deliveries_to_assign.pop(node_id))
        
        step = {'node_id': node_id, 'pickups': p, 'deliveries': d, 'unloads': []}
        final_steps.append(step)

    total_distance = env.get_route_distance(full_path)
    return final_steps, total_distance


def cheapest_insertion(current_tour: List[int], nodes_to_insert: set, get_path_distance_func) -> List[int]:
    """
    Inserts a set of nodes into a tour using the cheapest insertion heuristic.
    This finds the best node and the best position to insert it in one global step.
    """
    if not nodes_to_insert:
        return current_tour
        
    un_inserted_nodes = set(nodes_to_insert)
    tour = list(current_tour)

    while un_inserted_nodes:
        best_insertion_cost = float('inf')
        best_node_to_insert = None
        best_insertion_index = -1

        # For each un-inserted waypoint C, find the best place to insert it.
        # This loop finds the best insertion across ALL un-inserted nodes.
        for node_c in un_inserted_nodes:
            # Check every segment A -> B in the tour
            for i in range(len(tour) - 1):
                node_a = tour[i]
                node_b = tour[i + 1]
                
                # Calculate the insertion cost: dist(A,C) + dist(C,B) - dist(A,B)
                cost = (get_path_distance_func(node_a, node_c) +
                        get_path_distance_func(node_c, node_b) -
                        get_path_distance_func(node_a, node_b))
                
                if cost < best_insertion_cost:
                    best_insertion_cost = cost
                    best_node_to_insert = node_c
                    best_insertion_index = i + 1

        # Perform the single best insertion found in the loops above
        if best_node_to_insert is not None:
            tour.insert(best_insertion_index, best_node_to_insert)
            un_inserted_nodes.remove(best_node_to_insert)
        else:
            # This case should ideally not be reached if nodes_to_insert is not empty
            # and the graph is connected, but it's a safe exit.
            break 

    return tour


# --- Post-Processing Helpers ---

def _build_route_for_orders(
    env: LogisticsEnvironment,
    vehicle_id: str,
    order_ids: List[str],
    current_inventory: Dict[str, Dict[str, int]],
    order_details: Dict,
    skus_data: Dict,
    get_path_distance_func: callable,
    adjacency_list: Dict
) -> Optional[Tuple[Dict, List[Dict]]]:
    """
    Attempts to build a complete, valid route for a given vehicle and set of orders.
    Returns a tuple of (route_dict, inventory_changes) or None if impossible.
    """
    if not order_ids:
        return None
        
    temp_inventory = copy.deepcopy(current_inventory)
    
    vehicle = env.get_vehicle_by_id(vehicle_id)
    home_warehouse_node_id = env.get_vehicle_home_warehouse(vehicle.id)

    cluster_requirements = defaultdict(int)
    for oid in order_ids:
        for sku_id, qty in order_details[oid]['reqs'].items():
            cluster_requirements[sku_id] += qty
    
    pickup_ops_by_wh_id = defaultdict(list)
    inventory_changes = []
    is_fulfillable = True
    
    seed_customer_node_id = order_details[order_ids[0]]['node']

    for sku_id, needed_qty in cluster_requirements.items():
        candidate_whs = [wh_id for wh_id, inv in temp_inventory.items() if inv.get(sku_id, 0) > 0]
        if not candidate_whs:
            is_fulfillable = False
            break
        
        def sourcing_cost(wh_id, sku_id_to_source):
            wh_node = env.get_warehouse_by_id(wh_id).location.id
            distance = get_path_distance_func(home_warehouse_node_id, wh_node) + get_path_distance_func(wh_node, seed_customer_node_id)
            inventory = temp_inventory[wh_id].get(sku_id_to_source, 0)
            penalty = 1.0 / (inventory + 0.1)
            return distance * (1 + penalty)

        candidate_whs.sort(key=lambda wh_id: sourcing_cost(wh_id, sku_id))
        
        qty_to_find = needed_qty
        for wh_id in candidate_whs:
            available_qty = temp_inventory[wh_id].get(sku_id, 0)
            take_qty = min(qty_to_find, available_qty)
            if take_qty > 0:
                pickup_ops_by_wh_id[wh_id].append({'warehouse_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                inventory_changes.append({'wh_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                temp_inventory[wh_id][sku_id] -= take_qty
                qty_to_find -= take_qty
            if qty_to_find == 0:
                break
        if qty_to_find > 0:
            is_fulfillable = False
            break
    
    if not is_fulfillable:
        return None

    pickup_nodes = {env.get_warehouse_by_id(wh_id).location.id for wh_id in pickup_ops_by_wh_id}
    delivery_nodes = {order_details[oid]['node'] for oid in order_ids}

    tour_waypoints = []
    PERMUTATION_THRESHOLD = 7
    if 0 < len(pickup_nodes) + len(delivery_nodes) <= PERMUTATION_THRESHOLD:
        min_route_dist = float('inf')
        best_tour_config = (list(pickup_nodes), list(delivery_nodes))
        for p_perm in permutations(pickup_nodes):
            current_node, p_dist = home_warehouse_node_id, 0
            for node in p_perm:
                p_dist += get_path_distance_func(current_node, node)
                current_node = node
            last_pickup_node = current_node
            for d_perm in permutations(delivery_nodes):
                current_node, d_dist = last_pickup_node, 0
                for node in d_perm:
                    d_dist += get_path_distance_func(current_node, node)
                    current_node = node
                total_dist = p_dist + d_dist + get_path_distance_func(current_node, home_warehouse_node_id)
                if total_dist < min_route_dist:
                    min_route_dist = total_dist
                    best_tour_config = (list(p_perm), list(d_perm))
        tour_waypoints = best_tour_config[0] + best_tour_config[1]
    else:
        initial_tour = [home_warehouse_node_id, home_warehouse_node_id]
        pickup_tour = cheapest_insertion(initial_tour, pickup_nodes, get_path_distance_func)
        full_tour = cheapest_insertion(pickup_tour, delivery_nodes, get_path_distance_func)
        tour_waypoints = full_tour[1:-1]
    
    pickups_by_node = defaultdict(list)
    for wh_id, ops in pickup_ops_by_wh_id.items():
        node_id = env.get_warehouse_by_id(wh_id).location.id
        pickups_by_node[node_id].extend(ops)
    
    deliveries_by_node = defaultdict(list)
    for oid in order_ids:
        node_id = order_details[oid]['node']
        deliveries_by_node[node_id].extend([{'order_id': oid, 'sku_id': s, 'quantity': q} for s, q in order_details[oid]['reqs'].items()])

    pickup_nodes_in_tour_order = [wp for wp in tour_waypoints if wp in pickup_nodes]
    last_pickup_node = pickup_nodes_in_tour_order[-1] if pickup_nodes_in_tour_order else None

    final_steps, total_distance = construct_steps_from_waypoints(
        env, tour_waypoints, pickups_by_node, deliveries_by_node, 
        home_warehouse_node_id, adjacency_list, last_pickup_node
    )

    if final_steps and total_distance <= vehicle.max_distance:
        route_dict = {'vehicle_id': vehicle_id, 'steps': final_steps}
        return route_dict, inventory_changes
    else:
        return None

def _parse_solution_details(env, solution, order_details):
    """Parses a solution dict to create a list of detailed route objects."""
    parsed_routes = []
    order_to_route_map = {}
    
    for i, route_data in enumerate(solution.get('routes', [])):
        orders_in_route = set()
        for step in route_data.get('steps', []):
            for delivery in step.get('deliveries', []):
                orders_in_route.add(delivery['order_id'])
        
        for order_id in orders_in_route:
            order_to_route_map[order_id] = i
        
        route_orders_list = list(orders_in_route)
        total_weight = sum(order_details[oid]['weight'] for oid in route_orders_list)
        total_volume = sum(order_details[oid]['volume'] for oid in route_orders_list)
        
        parsed_routes.append({
            'route_idx': i,
            'vehicle_id': route_data['vehicle_id'],
            'order_ids': route_orders_list,
            'original_route': route_data,
            'cost': env.calculate_solution_cost({'routes': [route_data]}),
            'weight': total_weight,
            'volume': total_volume,
        })
        
    return parsed_routes, order_to_route_map

def _attempt_relocate_move(
    env: LogisticsEnvironment,
    current_solution: Dict,
    route_idx_from: int,
    route_idx_to: int,
    order_id_to_move: str,
    parsed_routes: List[Dict],
    master_inventory: Dict,
    order_details: Dict,
    skus_data: Dict,
    get_path_distance_func: callable,
    adjacency_list: Dict
) -> Optional[Dict]:
    """
    Evaluates relocating an order. If successful and feasible, returns a complete new solution dictionary.
    Otherwise, returns None.
    """
    route_from_details = parsed_routes[route_idx_from]
    route_to_details = parsed_routes[route_idx_to]
    order_to_move_details = order_details[order_id_to_move]

    vehicle_to = env.get_vehicle_by_id(route_to_details['vehicle_id'])

    new_weight_to = route_to_details['weight'] + order_to_move_details['weight']
    new_volume_to = route_to_details['volume'] + order_to_move_details['volume']
    if new_weight_to > vehicle_to.capacity_weight or new_volume_to > vehicle_to.capacity_volume:
        return None

    new_orders_from = [oid for oid in route_from_details['order_ids'] if oid != order_id_to_move]
    new_orders_to = route_to_details['order_ids'] + [order_id_to_move]
    
    inventory_after_move_attempt = copy.deepcopy(master_inventory)
    
    for step in route_from_details['original_route'].get('steps', []):
        for pickup in step.get('pickups', []):
            wh_id, sku_id, qty = pickup['warehouse_id'], pickup['sku_id'], pickup['quantity']
            inventory_after_move_attempt[wh_id][sku_id] += qty
            
    for step in route_to_details['original_route'].get('steps', []):
        for pickup in step.get('pickups', []):
            wh_id, sku_id, qty = pickup['warehouse_id'], pickup['sku_id'], pickup['quantity']
            inventory_after_move_attempt[wh_id][sku_id] += qty

    rebuilt_route_from = None
    if new_orders_from:
        vehicle_from_id = route_from_details['vehicle_id']
        result = _build_route_for_orders(
            env, vehicle_from_id, new_orders_from, inventory_after_move_attempt, 
            order_details, skus_data, get_path_distance_func, adjacency_list
        )
        if result is None: return None
        rebuilt_route_from, changes_from = result
        for change in changes_from:
            inventory_after_move_attempt[change['wh_id']][change['sku_id']] -= change['quantity']
    
    vehicle_to_id = route_to_details['vehicle_id']
    result = _build_route_for_orders(
        env, vehicle_to_id, new_orders_to, inventory_after_move_attempt,
        order_details, skus_data, get_path_distance_func, adjacency_list
    )
    if result is None: return None
    rebuilt_route_to, _ = result

    new_solution = {'routes': []}
    for i in range(len(current_solution['routes'])):
        if i != route_idx_from and i != route_idx_to:
            new_solution['routes'].append(current_solution['routes'][i])
            
    if rebuilt_route_from:
        new_solution['routes'].append(rebuilt_route_from)
    new_solution['routes'].append(rebuilt_route_to)
    
    return new_solution

# --- Main Solver Logic ---

def my_solver(env: LogisticsEnvironment) -> Dict:
    # --- 1. Initialization and Data Preparation ---
    solution = {"routes": []}
    unassigned_order_ids = set(env.get_all_order_ids())
    skus_data = {sku_id: env.skus[sku_id] for sku_id in env.skus}
    local_inventory = {wh.id: wh.inventory.copy() for wh in env.warehouses.values()}
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})
    
    order_details = {}
    for oid in unassigned_order_ids:
        order = env.orders[oid]
        requirements = order.requested_items
        weight = sum(skus_data[s_id].weight * qty for s_id, qty in requirements.items())
        volume = sum(skus_data[s_id].volume * qty for s_id, qty in requirements.items())
        order_details[oid] = {'weight': weight, 'volume': volume, 'reqs': requirements, 'node': order.destination.id}

    distance_cache = {}
    def get_path_distance(start_node, end_node):
        if start_node == end_node: return 0.0
        if (start_node, end_node) in distance_cache: return distance_cache[(start_node, end_node)]
        path = bfs(start_node, end_node, adjacency_list)
        dist = env.get_route_distance(path) if path else float('inf')
        distance_cache[(start_node, end_node)] = dist
        return dist

    # --- PHASE 1: Main Assignment Loop (Clustering for Efficiency) ---
    for vehicle in sorted(env.get_all_vehicles(), key=lambda v: v.max_distance, reverse=True):
        if not unassigned_order_ids: break
        
        home_warehouse_node_id = env.get_vehicle_home_warehouse(vehicle.id)
        
        best_seed_order_id = None
        sorted_potential_seeds = sorted(list(unassigned_order_ids), key=lambda oid: get_path_distance(home_warehouse_node_id, order_details[oid]['node']))
        for oid in sorted_potential_seeds:
            if (vehicle.capacity_weight >= order_details[oid]['weight'] and vehicle.capacity_volume >= order_details[oid]['volume']):
                best_seed_order_id = oid
                break
        if best_seed_order_id is None: continue

        orders_in_cluster = [best_seed_order_id]
        current_weight = order_details[best_seed_order_id]['weight']
        current_volume = order_details[best_seed_order_id]['volume']
        
        potential_orders_to_add = sorted(list(unassigned_order_ids - {best_seed_order_id}), key=lambda oid: get_path_distance(order_details[best_seed_order_id]['node'], order_details[oid]['node']))
        for oid in potential_orders_to_add:
            order_data = order_details[oid]
            if (current_weight + order_data['weight'] <= vehicle.capacity_weight and current_volume + order_data['volume'] <= vehicle.capacity_volume):
                orders_in_cluster.append(oid)
                current_weight += order_data['weight']
                current_volume += order_data['volume']

        result = _build_route_for_orders(
            env, vehicle.id, orders_in_cluster, local_inventory,
            order_details, skus_data, get_path_distance, adjacency_list
        )

        if result:
            route, inventory_changes = result
            solution['routes'].append(route)
            unassigned_order_ids -= set(orders_in_cluster)
            for change in inventory_changes:
                local_inventory[change['wh_id']][change['sku_id']] -= change['quantity']
    
    # --- PHASE 2: Most Constrained First Rescue Phase ---
    if unassigned_order_ids:
        print(f"\n--- Entering Rescue Phase for {len(unassigned_order_ids)} orders ---")
        
        used_vehicle_ids = {route['vehicle_id'] for route in solution['routes']}
        available_vehicles = [v for v in env.get_all_vehicles() if v.id not in used_vehicle_ids]
        order_to_feasible_routes = defaultdict(list)
        
        print("Pre-computing all feasible (order, vehicle) pairings...")
        for order_id in list(unassigned_order_ids):
            order_data = order_details[order_id]

            for vehicle in available_vehicles:
                home_warehouse_node_id = env.get_vehicle_home_warehouse(vehicle.id)
                delivery_node_id = order_data['node']

                if vehicle.capacity_weight < order_data['weight'] or vehicle.capacity_volume < order_data['volume']:
                    continue
                
                required_skus = set(order_data['reqs'].keys())
                dest_component_nodes = find_reachable_nodes(delivery_node_id, adjacency_list)

                if home_warehouse_node_id not in dest_component_nodes: continue

                viable_whs = [wh_id for wh_id, inv in local_inventory.items() if env.get_warehouse_by_id(wh_id).location.id in dest_component_nodes and any(sku in inv and inv[sku] > 0 for sku in required_skus) and get_path_distance(env.get_warehouse_by_id(wh_id).location.id, delivery_node_id) != float('inf')]
                
                component_inventory = defaultdict(int)
                for wh_id in viable_whs:
                    for sku_id in required_skus:
                        component_inventory[sku_id] += local_inventory[wh_id].get(sku_id, 0)
                
                is_fulfillable = all(component_inventory.get(sku, 0) >= qty for sku, qty in order_data['reqs'].items())
                if not is_fulfillable: continue

                pickup_ops_by_wh_id, inventory_changes, remaining_reqs = defaultdict(list), [], order_data['reqs'].copy()
                viable_whs.sort(key=lambda wh_id: get_path_distance(env.get_warehouse_by_id(wh_id).location.id, delivery_node_id))
                
                for wh_id in viable_whs:
                    if not remaining_reqs: break
                    for sku_id, needed_qty in list(remaining_reqs.items()):
                        available_qty = local_inventory[wh_id].get(sku_id, 0)
                        if available_qty > 0:
                            take_qty = min(needed_qty, available_qty)
                            pickup_ops_by_wh_id[wh_id].append({'warehouse_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                            inventory_changes.append({'wh_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                            remaining_reqs[sku_id] -= take_qty
                            if remaining_reqs[sku_id] == 0: del remaining_reqs[sku_id]
                
                pickup_nodes = {env.get_warehouse_by_id(wh_id).location.id for wh_id in pickup_ops_by_wh_id.keys()}
                min_tour_dist, best_tour_waypoints = float('inf'), None

                for p_perm in permutations(pickup_nodes):
                    current_node, current_dist, possible = home_warehouse_node_id, 0, True
                    for next_node in p_perm:
                        segment_dist = get_path_distance(current_node, next_node)
                        if segment_dist == float('inf'): possible = False; break
                        current_dist += segment_dist
                        current_node = next_node
                    if not possible: continue
                    current_dist += get_path_distance(current_node, delivery_node_id)
                    if current_dist < min_tour_dist: min_tour_dist = current_dist; best_tour_waypoints = list(p_perm) + [delivery_node_id]

                if best_tour_waypoints is None: continue
                
                tour_waypoints = best_tour_waypoints
                pickups_by_node = defaultdict(list)
                for wh_id, ops in pickup_ops_by_wh_id.items(): pickups_by_node[env.get_warehouse_by_id(wh_id).location.id].extend(ops)
                deliveries_by_node = {delivery_node_id: [{'order_id': order_id, 'sku_id': s, 'quantity': q} for s, q in order_data['reqs'].items()]}
                
                pickup_nodes_in_tour_order = [wp for wp in tour_waypoints if wp in pickup_nodes]
                last_pickup_node_in_tour = pickup_nodes_in_tour_order[-1] if pickup_nodes_in_tour_order else None
                
                final_steps, total_distance = construct_steps_from_waypoints(env, tour_waypoints, pickups_by_node, deliveries_by_node, home_warehouse_node_id, adjacency_list, last_pickup_node_in_tour)

                if final_steps and total_distance <= vehicle.max_distance:
                    order_to_feasible_routes[order_id].append({'vehicle_id': vehicle.id, 'steps': final_steps, 'distance': total_distance, 'inventory_changes': inventory_changes})

        print("Assigning routes based on 'most constrained first' heuristic...")
        while True:
            orders_with_options = { oid: routes for oid, routes in order_to_feasible_routes.items() if routes and oid in unassigned_order_ids }
            if not orders_with_options: break

            most_constrained_order_id = min(orders_with_options.keys(), key=lambda oid: len(orders_with_options[oid]))
            best_route = min(orders_with_options[most_constrained_order_id], key=lambda route: route['distance'])
            assigned_vehicle_id = best_route['vehicle_id']

            print(f"  > Assigning order {most_constrained_order_id} to vehicle {assigned_vehicle_id} (most constrained).")
            solution['routes'].append({'vehicle_id': assigned_vehicle_id, 'steps': best_route['steps']})
            unassigned_order_ids.remove(most_constrained_order_id)
            
            for change in best_route['inventory_changes']: local_inventory[change['wh_id']][change['sku_id']] -= change['quantity']
            for oid in list(order_to_feasible_routes.keys()): order_to_feasible_routes[oid] = [r for r in order_to_feasible_routes[oid] if r['vehicle_id'] != assigned_vehicle_id]
            for oid in list(order_to_feasible_routes.keys()):
                valid_routes_after_update = []
                for route in order_to_feasible_routes[oid]:
                    is_still_possible = True
                    for change in route['inventory_changes']:
                        if local_inventory[change['wh_id']].get(change['sku_id'], 0) < change['quantity']: is_still_possible = False; break
                    if is_still_possible: valid_routes_after_update.append(route)
                order_to_feasible_routes[oid] = valid_routes_after_update
        
        if unassigned_order_ids: print(f"  > Could not rescue {len(unassigned_order_ids)} orders due to constraints.")
        print("--- Rescue Phase Complete ---")

    # --- POST-PROCESSING IMPROVEMENT LOOP ---
    print("\n--- Starting Post-Processing Improvement Phase ---")
    
    MAX_IMPROVEMENT_ITERATIONS = 2
    for i in range(MAX_IMPROVEMENT_ITERATIONS):
        print(f"Improvement Iteration {i+1}/{MAX_IMPROVEMENT_ITERATIONS}...")
        improvement_found_in_iteration = False

        current_solution_cost = env.calculate_solution_cost(solution)
        parsed_routes, order_to_route_map = _parse_solution_details(env, solution, order_details)
        all_routed_orders = list(order_to_route_map.keys())
        
        made_improvement_this_pass = False
        for order_id_to_move in all_routed_orders:
            if made_improvement_this_pass: break
            
            route_idx_from = order_to_route_map[order_id_to_move]
            
            for route_idx_to in range(len(parsed_routes)):
                if route_idx_from == route_idx_to: continue
                
                new_solution_candidate = _attempt_relocate_move(
                    env, solution, route_idx_from, route_idx_to, order_id_to_move,
                    parsed_routes, local_inventory, order_details, skus_data, 
                    get_path_distance, adjacency_list
                )
                
                if new_solution_candidate:
                    new_cost = env.calculate_solution_cost(new_solution_candidate)
                    if new_cost < current_solution_cost:
                        print(f"  > Relocate SUCCESS: Order {order_id_to_move} to route {route_idx_to}. Cost reduced from {current_solution_cost:.2f} to {new_cost:.2f}.")
                        solution = new_solution_candidate
                        improvement_found_in_iteration = True
                        made_improvement_this_pass = True
                        break
        
        if not improvement_found_in_iteration:
            print("No further improvements found in this iteration. Stopping.")
            break
            
    print("--- Post-Processing Complete ---")
    return solution


if __name__ == '__main__':
    print("Running my_solver locally for testing...")
    try:
        env = LogisticsEnvironment()
        env.generate_new_scenario(seed=42) 
        print(f"Solving for {len(env.orders)} orders...")
        solution = my_solver(env)
        print(f"\nGenerated {len(solution.get('routes', []))} routes.")
        
        is_valid, message, details = env.validate_solution_complete(solution)
        
        if is_valid:
            print("Solution is valid.")
            cost = env.calculate_solution_cost(solution)
            print(f"Total solution cost: {cost:.2f}")
            fulfillment = env.get_solution_fulfillment_summary(solution)
            unfulfilled = {k: v for k, v in fulfillment['order_fulfillment_details'].items() if v['fulfillment_rate'] < 100}
            print("\nUnfulfilled/Partially Fulfilled Orders:")
            print(unfulfilled if unfulfilled else "None - all orders fulfilled!")
        else:
            print(f"SOLUTION IS INVALID: {message}")
            if details and 'invalid_routes' in details:
                invalid_route_data = details['invalid_routes'][0]['route_data']
                debug_route(env, invalid_route_data)
            elif details:
                 print("Detailed errors:", details)

    except Exception as e:
        print(f"An error occurred during local testing: {e}")
        import traceback
        traceback.print_exc()