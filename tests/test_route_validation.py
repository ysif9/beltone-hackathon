"""
Test script to validate individual routes using validate_route_steps.
"""
import sys
from pathlib import Path

# Add parent directory to path to import solver
sys.path.insert(0, str(Path(__file__).parent.parent))

from robin_logistics import LogisticsEnvironment
from solver import solver


def validate_all_routes(env, solution):
    """Validate each route individually using validate_route_steps.
    
    Args:
        env: LogisticsEnvironment instance
        solution: Solution dictionary with routes
        
    Returns:
        Tuple of (all_valid, results_list)
    """
    print("\n" + "=" * 80)
    print("Validating Individual Routes with validate_route_steps")
    print("=" * 80)
    
    results = []
    all_valid = True
    
    for idx, route in enumerate(solution['routes']):
        vehicle_id = route['vehicle_id']
        steps = route['steps']
        
        print(f"\nRoute {idx + 1}/{len(solution['routes'])}: Vehicle {vehicle_id}")
        print(f"  Steps: {len(steps)}")
        
        # Validate using validate_route_steps
        is_valid, message = env.validator.validate_route_steps(vehicle_id, steps)
        
        result = {
            'route_index': idx,
            'vehicle_id': vehicle_id,
            'steps_count': len(steps),
            'is_valid': is_valid,
            'message': message
        }
        results.append(result)
        
        if is_valid:
            print(f"  ✅ VALID: {message}")
        else:
            print(f"  ❌ INVALID: {message}")
            all_valid = False
            
            # Print route details for debugging
            print(f"  Route details:")
            for step_idx, step in enumerate(steps):
                print(f"    Step {step_idx + 1}: Node {step['node_id']}")
                if step.get('pickups'):
                    print(f"      Pickups: {len(step['pickups'])} items")
                if step.get('deliveries'):
                    print(f"      Deliveries: {len(step['deliveries'])} items")
    
    return all_valid, results


def print_validation_summary(all_valid, results):
    """Print a summary of validation results."""
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    
    valid_count = sum(1 for r in results if r['is_valid'])
    invalid_count = len(results) - valid_count
    
    print(f"Total routes: {len(results)}")
    print(f"Valid routes: {valid_count}")
    print(f"Invalid routes: {invalid_count}")
    
    if invalid_count > 0:
        print("\nInvalid routes:")
        for r in results:
            if not r['is_valid']:
                print(f"  Route {r['route_index'] + 1} (Vehicle {r['vehicle_id']}): {r['message']}")
    
    if all_valid:
        print("\n✅ ALL ROUTES ARE VALID!")
    else:
        print(f"\n❌ {invalid_count} ROUTE(S) FAILED VALIDATION")
    
    return all_valid


def main():
    print("=" * 80)
    print("Route Validation Test using validate_route_steps")
    print("=" * 80)
    
    # Create environment and run solver
    print("\nInitializing environment...")
    env = LogisticsEnvironment()
    
    print("\nRunning solver...")
    solution = solver(env)
    
    print(f"\nSolution generated with {len(solution['routes'])} routes")
    
    # Validate all routes individually
    all_valid, results = validate_all_routes(env, solution)
    
    # Print summary
    success = print_validation_summary(all_valid, results)
    
    # Also run business logic validation for comparison
    print("\n" + "=" * 80)
    print("Business Logic Validation (for comparison)")
    print("=" * 80)
    is_valid_business, message_business = env.validate_solution_business_logic(solution)
    
    if is_valid_business:
        print(f"✅ Business logic validation PASSED: {message_business}")
    else:
        print(f"❌ Business logic validation FAILED: {message_business}")
    
    # Final summary
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"Individual route validation: {'✅ PASS' if success else '❌ FAIL'}")
    print(f"Business logic validation: {'✅ PASS' if is_valid_business else '❌ FAIL'}")
    
    return success and is_valid_business


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)

