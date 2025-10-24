from typing import Dict, Any, List

from robin_logistics import LogisticsEnvironment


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
