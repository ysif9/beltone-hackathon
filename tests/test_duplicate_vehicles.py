"""
Test script to reproduce and diagnose duplicate vehicle assignment error.
"""
import sys
from pathlib import Path

# Add parent directory to path to import solver
sys.path.insert(0, str(Path(__file__).parent.parent))

from robin_logistics import LogisticsEnvironment
from solver import solver
from collections import defaultdict


def check_duplicate_vehicles(solution):
    """Check if any vehicle is assigned to multiple routes."""
    vehicle_routes = defaultdict(list)
    
    for idx, route in enumerate(solution['routes']):
        vehicle_id = route['vehicle_id']
        vehicle_routes[vehicle_id].append(idx)
    
    duplicates = {vid: routes for vid, routes in vehicle_routes.items() if len(routes) > 1}
    
    if duplicates:
        print("\n❌ DUPLICATE VEHICLE ASSIGNMENTS FOUND:")
        for vehicle_id, route_indices in duplicates.items():
            print(f"  Vehicle '{vehicle_id}' is assigned to {len(route_indices)} routes: {route_indices}")
        return False
    else:
        print("\n✅ No duplicate vehicle assignments found")
        return True


def main():
    print("=" * 80)
    print("Testing for Duplicate Vehicle Assignments")
    print("=" * 80)
    
    # Create environment and run solver
    print("\nInitializing environment...")
    env = LogisticsEnvironment()
    
    print("\nRunning solver...")
    solution = solver(env)
    
    print(f"\nSolution generated with {len(solution['routes'])} routes")
    
    # Check for duplicate vehicles
    no_duplicates = check_duplicate_vehicles(solution)
    
    # Run business logic validation
    print("\n" + "=" * 80)
    print("Running Business Logic Validation")
    print("=" * 80)
    is_valid, message = env.validate_solution_business_logic(solution)
    
    if is_valid:
        print(f"✅ Business logic validation PASSED: {message}")
    else:
        print(f"❌ Business logic validation FAILED: {message}")
    
    # Run complete validation
    print("\n" + "=" * 80)
    print("Running Complete Validation")
    print("=" * 80)
    try:
        result = env.validate_solution_complete(solution)
        # Handle different return types
        if isinstance(result, tuple) and len(result) == 2:
            is_valid_complete, message_complete = result
        else:
            # If it returns something else, just check if it's truthy
            is_valid_complete = bool(result)
            message_complete = str(result)

        if is_valid_complete:
            print(f"✅ Complete validation PASSED: {message_complete}")
        else:
            print(f"❌ Complete validation FAILED: {message_complete}")
    except Exception as e:
        print(f"⚠️  Complete validation error: {e}")
        is_valid_complete = False
        message_complete = str(e)
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total routes: {len(solution['routes'])}")
    print(f"Unique vehicles used: {len(set(r['vehicle_id'] for r in solution['routes']))}")
    print(f"No duplicate vehicles: {no_duplicates}")
    print(f"Business logic valid: {is_valid}")
    print(f"Complete validation: {is_valid_complete}")
    
    return no_duplicates and is_valid and is_valid_complete


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)

