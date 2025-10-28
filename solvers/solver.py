#!/usr/bin/env python3
"""
THE WORKING SOLVER.

This script implements a robust clustering-based solver with:
1.  Smarter Sourcing: Chooses warehouses that are "on the way" and penalizes taking from
    low-stock warehouses to preserve inventory.
2.  Smarter Clustering: Groups nearby orders for a single vehicle.
3.  Correct Pathfinding: Uses BFS for all distance calculations.
4.  Interleaved Routing: A flexible, constraint-aware cheapest insertion heuristic that
    builds a single, optimal tour with interleaved pickups and deliveries, dynamically
    managing vehicle capacity and respecting precedence constraints (pickups before delivery).
5.  Two-Phase Solving: A primary clustering phase for efficiency, followed by a
    robust "rescue phase" that uses a "Most Constrained First" heuristic with
    connectivity-aware sourcing to handle complex orders and partitioned networks.
6.  Post-Processing Improvement: An iterative phase that uses "relocate" moves
    to shift orders between routes, fixing suboptimal initial assignments and reducing cost.
"""
from robin_logistics import LogisticsEnvironment
from typing import Dict, List, Optional, Tuple, Any, Set
from collections import deque, defaultdict
from itertools import permutations
import copy
import math

# --- Phase 1: Foundational Changes - Data Structures and Helper Functions ---

class StopPoint:
    """A unified representation for a stop in a vehicle's tour."""
    def __init__(self, stop_id: str, node_id: int, stop_type: str, order_id: Optional[str],
                 items: Dict[str, int], weight_change: float, volume_change: float):
        self.stop_id = stop_id
        self.node_id = node_id
        self.stop_type = stop_type
        self.order_id = order_id
        self.items = items
        self.weight_change = weight_change
        self.volume_change = volume_change

    def __repr__(self):
        return f"StopPoint({self.stop_id} @ Node {self.node_id})"

def is_tour_segment_capacity_feasible(tour_segment: List[StopPoint], vehicle) -> bool:
    """
    Simulates a route segment to check if vehicle capacity is ever exceeded.
    Adds a small epsilon to handle floating point inaccuracies.
    """
    current_weight, current_volume = 0.0, 0.0
    epsilon = 1e-9
    max_weight = vehicle.capacity_weight + epsilon
    max_volume = vehicle.capacity_volume + epsilon

    for stop in tour_segment:
        current_weight += stop.weight_change
        current_volume += stop.volume_change
        if current_weight > max_weight or current_volume > max_volume:
            return False
    return True

# --- Global Helper Functions ---

def bfs(start_node: int, end_node: int, adjacency_list: Dict[int, List[int]]) -> Optional[List[int]]:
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
    if start_node not in adjacency_list: return {start_node}
    q = deque([start_node])
    visited = {start_node}
    while q:
        curr = q.popleft()
        for neighbor in adjacency_list.get(curr, []):
            if neighbor not in visited:
                visited.add(neighbor)
                q.append(neighbor)
    return visited

# --- Phase 2: The Core Algorithm - `build_interleaved_route` ---

def build_interleaved_route(
    vehicle,
    home_warehouse_node_id: int,
    list_of_stop_points: List[StopPoint],
    precedence_map: Dict[str, set],
    distance_func: callable
) -> Optional[Tuple[List[StopPoint], float]]:
    home_stop = StopPoint('depot_start', home_warehouse_node_id, 'depot', None, {}, 0, 0)
    tour: List[StopPoint] = [home_stop, home_stop]
    unvisited_stops: Set[StopPoint] = set(list_of_stop_points)

    while unvisited_stops:
        best_insertion_cost = float('inf')
        best_stop_to_insert = None
        best_insertion_index = -1

        for stop_to_insert in unvisited_stops:
            for i in range(len(tour) - 1):
                candidate_tour = tour[:i+1] + [stop_to_insert] + tour[i+1:]
                is_precedence_valid = True
                if stop_to_insert.stop_type == 'delivery':
                    required_pickups = precedence_map.get(stop_to_insert.stop_id, set())
                    stops_before_insertion = {s.stop_id for s in candidate_tour[:i+2]}
                    if not required_pickups.issubset(stops_before_insertion):
                        is_precedence_valid = False
                
                if is_precedence_valid and stop_to_insert.stop_type == 'pickup':
                    delivery_stop_id_prefix = f"d_"
                    for stop in candidate_tour[i+2:]:
                        if stop.stop_id.startswith(delivery_stop_id_prefix):
                            if stop_to_insert.stop_id in precedence_map.get(stop.stop_id, set()):
                                is_precedence_valid = False
                                break
                if not is_precedence_valid: continue
                if not is_tour_segment_capacity_feasible(candidate_tour, vehicle): continue

                node_a, node_b = tour[i], tour[i+1]
                cost = (distance_func(node_a.node_id, stop_to_insert.node_id) +
                        distance_func(stop_to_insert.node_id, node_b.node_id) -
                        distance_func(node_a.node_id, node_b.node_id))

                if cost < best_insertion_cost:
                    best_insertion_cost, best_stop_to_insert, best_insertion_index = cost, stop_to_insert, i + 1
        
        if best_stop_to_insert:
            tour.insert(best_insertion_index, best_stop_to_insert)
            unvisited_stops.remove(best_stop_to_insert)
        else:
            return None

    total_distance = sum(distance_func(tour[i].node_id, tour[i+1].node_id) for i in range(len(tour) - 1))
    return tour, total_distance


def format_tour_into_steps(
    env: LogisticsEnvironment,
    tour: List[StopPoint],
    adjacency_list: Dict
) -> Tuple[Optional[List[Dict]], float]:
    if not tour or len(tour) <= 1: return None, 0.0

    pickups_by_node = defaultdict(list)
    deliveries_by_node = defaultdict(list)
    for stop in tour:
        if stop.stop_type == 'pickup':
            wh_id = stop.stop_id.split('_')[-1]
            for sku_id, quantity in stop.items.items():
                pickups_by_node[stop.node_id].append({'warehouse_id': wh_id, 'sku_id': sku_id, 'quantity': quantity})
        elif stop.stop_type == 'delivery':
            for sku_id, quantity in stop.items.items():
                 deliveries_by_node[stop.node_id].append({'order_id': stop.order_id, 'sku_id': sku_id, 'quantity': quantity})

    full_path = [tour[0].node_id]
    for i in range(len(tour) - 1):
        start_node, end_node = tour[i].node_id, tour[i+1].node_id
        if start_node == end_node: continue
        path_segment = bfs(start_node, end_node, adjacency_list)
        if not path_segment: return None, float('inf')
        full_path.extend(path_segment[1:])

    final_steps = []
    pickups_to_assign = defaultdict(deque, {k: deque(v) for k, v in pickups_by_node.items()})
    deliveries_to_assign = defaultdict(deque, {k: deque(v) for k, v in deliveries_by_node.items()})
    for node_id in full_path:
        final_steps.append({'node_id': node_id, 'pickups': list(pickups_to_assign.pop(node_id, [])), 'deliveries': list(deliveries_to_assign.pop(node_id, [])), 'unloads': []})
    
    return final_steps, env.get_route_distance(full_path)

# --- Phase 3: Integration into the Main Solver ---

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
    if not order_ids: return None
    vehicle = env.get_vehicle_by_id(vehicle_id)
    home_warehouse_node_id = env.get_vehicle_home_warehouse(vehicle.id)
    temp_inventory = copy.deepcopy(current_inventory)
    
    sourcing_decisions, inventory_changes, is_fulfillable = [], [], True
    seed_customer_node_id = order_details[order_ids[0]]['node']
    reqs_by_sku = defaultdict(list)
    for oid in order_ids:
        for sku_id, qty in order_details[oid]['reqs'].items():
            reqs_by_sku[sku_id].append({'order_id': oid, 'quantity': qty})

    for sku_id, req_list in reqs_by_sku.items():
        needed_qty = sum(r['quantity'] for r in req_list)
        candidate_whs = [wh_id for wh_id, inv in temp_inventory.items() if inv.get(sku_id, 0) > 0]
        if not candidate_whs: is_fulfillable = False; break
        
        def sourcing_cost(wh_id):
            wh_node = env.get_warehouse_by_id(wh_id).location.id
            dist = get_path_distance_func(home_warehouse_node_id, wh_node) + get_path_distance_func(wh_node, seed_customer_node_id)
            inv = temp_inventory[wh_id].get(sku_id, 0)
            return dist * (1 + 1.0 / (inv + 0.1))

        candidate_whs.sort(key=sourcing_cost)
        sourced_from_wh = defaultdict(int)
        for wh_id in candidate_whs:
            take = min(needed_qty, temp_inventory[wh_id].get(sku_id, 0))
            if take > 0: sourced_from_wh[wh_id] += take; temp_inventory[wh_id][sku_id] -= take; needed_qty -= take
            if needed_qty == 0: break
        
        if needed_qty > 0: is_fulfillable = False; break
        for order_req in req_list:
            qty_to_assign = order_req['quantity']
            for wh_id, total_sourced in sourced_from_wh.items():
                if total_sourced > 0:
                    assign = min(qty_to_assign, total_sourced)
                    sourcing_decisions.append((order_req['order_id'], wh_id, sku_id, assign))
                    inventory_changes.append({'wh_id': wh_id, 'sku_id': sku_id, 'quantity': assign})
                    sourced_from_wh[wh_id] -= assign; qty_to_assign -= assign
                if qty_to_assign == 0: break
    if not is_fulfillable: return None

    stop_points, precedence_map = [], defaultdict(set)
    pickups_by_wh = defaultdict(lambda: {'items': defaultdict(int), 'weight': 0, 'volume': 0, 'orders_served': set()})
    for order_id, wh_id, sku_id, qty in sourcing_decisions:
        sku = skus_data[sku_id]
        pickups_by_wh[wh_id]['items'][sku_id] += qty
        pickups_by_wh[wh_id]['weight'] += sku.weight * qty
        pickups_by_wh[wh_id]['volume'] += sku.volume * qty
        pickups_by_wh[wh_id]['orders_served'].add(order_id)

    for wh_id, data in pickups_by_wh.items():
        stop_id = f"p_{wh_id}"
        stop = StopPoint(stop_id, env.get_warehouse_by_id(wh_id).location.id, 'pickup', None, data['items'], data['weight'], data['volume'])
        stop_points.append(stop)
        for order_id in data['orders_served']:
            precedence_map[f"d_{order_id}"].add(stop_id)

    for order_id in order_ids:
        stop_id = f"d_{order_id}"
        stop = StopPoint(stop_id, order_details[order_id]['node'], 'delivery', order_id, order_details[order_id]['reqs'], -order_details[order_id]['weight'], -order_details[order_id]['volume'])
        stop_points.append(stop)
    
    result = build_interleaved_route(vehicle, home_warehouse_node_id, stop_points, precedence_map, get_path_distance_func)
    if not result: return None
    tour, total_distance = result
    if total_distance > vehicle.max_distance: return None

    final_steps, _ = format_tour_into_steps(env, tour, adjacency_list)
    if final_steps:
        final_inv_changes = defaultdict(int)
        for change in inventory_changes: final_inv_changes[(change['wh_id'], change['sku_id'])] += change['quantity']
        formatted_changes = [{'wh_id': k[0], 'sku_id': k[1], 'quantity': v} for k, v in final_inv_changes.items()]
        return {'vehicle_id': vehicle_id, 'steps': final_steps}, formatted_changes
    return None

def _parse_solution_details(env, solution, order_details):
    parsed_routes = []
    order_to_route_map = {}
    for i, route_data in enumerate(solution.get('routes', [])):
        orders_in_route = {d['order_id'] for s in route_data.get('steps', []) for d in s.get('deliveries', [])}
        for order_id in orders_in_route: order_to_route_map[order_id] = i
        route_orders_list = list(orders_in_route)
        total_weight = sum(order_details[oid]['weight'] for oid in route_orders_list)
        total_volume = sum(order_details[oid]['volume'] for oid in route_orders_list)
        parsed_routes.append({'route_idx': i, 'vehicle_id': route_data['vehicle_id'], 'order_ids': route_orders_list, 'original_route': route_data, 'cost': env.calculate_solution_cost({'routes': [route_data]}), 'weight': total_weight, 'volume': total_volume})
    return parsed_routes, order_to_route_map

def _attempt_relocate_move(env, current_solution, route_idx_from, route_idx_to, order_id_to_move, parsed_routes, master_inventory, order_details, skus_data, get_path_distance_func, adjacency_list):
    route_from, route_to = parsed_routes[route_idx_from], parsed_routes[route_idx_to]
    vehicle_to = env.get_vehicle_by_id(route_to['vehicle_id'])
    if route_to['weight'] + order_details[order_id_to_move]['weight'] > vehicle_to.capacity_weight or \
       route_to['volume'] + order_details[order_id_to_move]['volume'] > vehicle_to.capacity_volume:
        return None

    new_orders_from = [oid for oid in route_from['order_ids'] if oid != order_id_to_move]
    new_orders_to = route_to['order_ids'] + [order_id_to_move]
    temp_inventory = copy.deepcopy(master_inventory)
    
    result_from = None
    if new_orders_from:
        result_from = _build_route_for_orders(env, route_from['vehicle_id'], new_orders_from, temp_inventory, order_details, skus_data, get_path_distance_func, adjacency_list)
        if result_from is None: return None
        for change in result_from[1]: temp_inventory[change['wh_id']][change['sku_id']] -= change['quantity']
    
    result_to = _build_route_for_orders(env, route_to['vehicle_id'], new_orders_to, temp_inventory, order_details, skus_data, get_path_distance_func, adjacency_list)
    if result_to is None: return None

    new_solution = {'routes': [r['original_route'] for r in parsed_routes if r['route_idx'] not in [route_idx_from, route_idx_to]]}
    if result_from: new_solution['routes'].append(result_from[0])
    new_solution['routes'].append(result_to[0])
    return new_solution

# --- Main Solver Logic ---
def my_solver(env: LogisticsEnvironment) -> Dict:
    solution = {"routes": []}
    unassigned_order_ids = set(env.get_all_order_ids())
    skus_data = {sku_id: env.skus[sku_id] for sku_id in env.skus}
    local_inventory = {wh.id: wh.inventory.copy() for wh in env.warehouses.values()}
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})
    order_details = {oid: {'weight': sum(skus_data[s_id].weight * qty for s_id, qty in env.orders[oid].requested_items.items()), 'volume': sum(skus_data[s_id].volume * qty for s_id, qty in env.orders[oid].requested_items.items()), 'reqs': env.orders[oid].requested_items, 'node': env.orders[oid].destination.id} for oid in unassigned_order_ids}
    distance_cache = {}
    def get_path_distance(start, end):
        if start == end: return 0.0
        if (start, end) in distance_cache: return distance_cache[(start, end)]
        path = bfs(start, end, adjacency_list)
        dist = env.get_route_distance(path) if path else float('inf')
        distance_cache[(start, end)] = dist
        return dist

    for vehicle in sorted(env.get_all_vehicles(), key=lambda v: (v.capacity_weight, v.max_distance), reverse=True):
        if not unassigned_order_ids: break
        home_node = env.get_vehicle_home_warehouse(vehicle.id)
        seeds = [oid for oid in unassigned_order_ids if order_details[oid]['weight'] <= vehicle.capacity_weight and order_details[oid]['volume'] <= vehicle.capacity_volume]
        if not seeds: continue
        seed_order = min(seeds, key=lambda oid: get_path_distance(home_node, order_details[oid]['node']))
        cluster = [seed_order]
        weight, volume = order_details[seed_order]['weight'], order_details[seed_order]['volume']
        
        potential_additions = sorted(unassigned_order_ids - {seed_order}, key=lambda oid: get_path_distance(order_details[seed_order]['node'], order_details[oid]['node']))
        for oid in potential_additions:
            if weight + order_details[oid]['weight'] <= vehicle.capacity_weight and volume + order_details[oid]['volume'] <= vehicle.capacity_volume:
                cluster.append(oid); weight += order_details[oid]['weight']; volume += order_details[oid]['volume']

        result = _build_route_for_orders(env, vehicle.id, cluster, local_inventory, order_details, skus_data, get_path_distance, adjacency_list)
        if result:
            route, changes = result
            solution['routes'].append(route); unassigned_order_ids -= set(cluster)
            for change in changes: local_inventory[change['wh_id']][change['sku_id']] -= change['quantity']
    
    if unassigned_order_ids:
        print(f"\n--- Entering Rescue Phase for {len(unassigned_order_ids)} orders ---")
        used_vehicles = {r['vehicle_id'] for r in solution['routes']}
        available_vehicles = [v for v in env.get_all_vehicles() if v.id not in used_vehicles]
        for order_id in sorted(list(unassigned_order_ids), key=lambda oid: order_details[oid]['weight'], reverse=True):
            if order_id not in unassigned_order_ids: continue
            best_route, best_cost = None, float('inf')
            for vehicle in available_vehicles:
                if order_details[order_id]['weight'] > vehicle.capacity_weight or order_details[order_id]['volume'] > vehicle.capacity_volume: continue
                result = _build_route_for_orders(env, vehicle.id, [order_id], local_inventory, order_details, skus_data, get_path_distance, adjacency_list)
                if result:
                    cost = env.calculate_solution_cost({'routes': [result[0]]})
                    if cost < best_cost: best_cost, best_route = cost, result
            if best_route:
                route, changes = best_route
                print(f"  > Rescuing order {order_id} with vehicle {route['vehicle_id']}.")
                solution['routes'].append(route); unassigned_order_ids.remove(order_id)
                available_vehicles = [v for v in available_vehicles if v.id != route['vehicle_id']]
                for change in changes: local_inventory[change['wh_id']][change['sku_id']] -= change['quantity']
        if unassigned_order_ids: print(f"  > Could not rescue {len(unassigned_order_ids)} orders.")
        print("--- Rescue Phase Complete ---")

    if len(solution['routes']) > 1:
        print("\n--- Starting Post-Processing Improvement Phase ---")
        master_inventory = {wh.id: wh.inventory.copy() for wh in env.warehouses.values()}
        for i in range(2):
            print(f"Improvement Iteration {i+1}/2...")
            cost = env.calculate_solution_cost(solution)
            parsed, order_map = _parse_solution_details(env, solution, order_details)
            orders = list(order_map.keys())
            import random
            random.shuffle(orders)
            improved = False
            for order_id in orders:
                idx_from = order_map[order_id]
                for idx_to in range(len(parsed)):
                    if idx_from == idx_to: continue
                    new_solution = _attempt_relocate_move(env, solution, idx_from, idx_to, order_id, parsed, master_inventory, order_details, skus_data, get_path_distance, adjacency_list)
                    if new_solution:
                        new_cost = env.calculate_solution_cost(new_solution)
                        if new_cost < cost:
                            print(f"  > Relocate SUCCESS: Order {order_id}. Cost reduced from {cost:.2f} to {new_cost:.2f}.")
                            solution, improved = new_solution, True
                            break
                if improved: break
            if not improved: print("No further improvements found."); break
        print("--- Post-Processing Complete ---")
    return solution

if __name__ == '__main__':
    print("Running my_solver locally for testing...")
    try:
        env = LogisticsEnvironment()
        custom_config = {'random_seed': 43, 'num_orders': 20, 'distance_control': {'radius_km': 15, 'density_strategy': 'clustered'}, 'warehouse_configs': [{'vehicle_counts': {'LightVan': 2}, 'sku_inventory_percentages': [50, 20, 10]}, {'vehicle_counts': {'MediumTruck': 1}, 'sku_inventory_percentages': [20, 50, 40]}, {'vehicle_counts': {'LightVan': 1}, 'sku_inventory_percentages': [30, 30, 50]}]}
        env.generate_scenario_from_config(custom_config)
        print(f"Solving for {len(env.orders)} orders...")
        solution = my_solver(env)
        print(f"\nGenerated {len(solution.get('routes', []))} routes.")
        is_valid, message, details = env.validate_solution_complete(solution)
        if is_valid:
            print("Solution is valid.")
            print(f"Total solution cost: {env.calculate_solution_cost(solution):.2f}")
            fulfillment = env.get_solution_fulfillment_summary(solution)
            if 'order_fulfillment_details' in fulfillment:
                fulfilled_count = sum(1 for details in fulfillment['order_fulfillment_details'].values() if details.get('fulfillment_rate', 0) >= 99.99)
                total_orders = fulfillment.get('total_orders', len(env.orders))
                print(f"Fulfilled orders: {fulfilled_count} / {total_orders}")
            else:
                print("Could not retrieve fulfillment details.")
        else:
            print(f"SOLUTION IS INVALID: {message}")
            if details: print("Detailed errors:", details)
    except Exception as e:
        print(f"An error occurred during local testing: {e}")
        import traceback
        traceback.print_exc()