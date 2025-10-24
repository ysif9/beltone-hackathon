#!/usr/bin/env python3
"""
Test script to identify validation errors in the unified modular solver.
"""

import sys
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent))

from robin_logistics import LogisticsEnvironment
from solvers.unified_modular_solver import my_solver


def test_single_scenario(scenario_file: str = None):
    """Test the solver on a single scenario and capture validation errors."""
    print("=" * 70)
    print("Testing Unified Modular Solver - Validation Check")
    print("=" * 70)
    print()
    
    # Load environment
    if scenario_file:
        env = LogisticsEnvironment(scenario_file)
        print(f"Testing scenario: {scenario_file}")
    else:
        env = LogisticsEnvironment()
        print("Testing default scenario")
    
    print()
    
    # Run solver
    try:
        solution = my_solver(env)
        print()
        print("=" * 70)
        print("Validating Solution")
        print("=" * 70)

        # Validate the solution
        validation_result = env.validate_solution_complete(solution)

        # Handle both 2-tuple and 3-tuple returns
        if len(validation_result) == 2:
            is_valid, message = validation_result
            details = None
        else:
            is_valid, message, details = validation_result

        if is_valid:
            print("✓ Solution is VALID")
            print(f"  Message: {message}")
        else:
            print("✗ Solution is INVALID")
            print(f"  Error: {message}")
            if details:
                print(f"  Details: {details}")

            # Try to get more details
            print()
            print("Detailed validation check:")

            # Check each route individually
            for i, route in enumerate(solution.get('routes', [])):
                print(f"\n  Route {i+1} (Vehicle: {route.get('vehicle_id', 'unknown')}):")

                # Validate using validator
                vehicle_id = route.get('vehicle_id')
                steps = route.get('steps', [])

                if vehicle_id and steps:
                    route_valid, route_msg = env.validator.validate_route_steps(vehicle_id, steps)

                    if route_valid:
                        print(f"    ✓ Valid")
                    else:
                        print(f"    ✗ Invalid: {route_msg}")

                        # Print route details
                        print(f"    Steps: {len(steps)}")
                        vehicle = env.get_vehicle_by_id(vehicle_id)
                        if vehicle:
                            print(f"    Vehicle capacity: {vehicle.capacity_weight}kg, {vehicle.capacity_volume}m³")
                            print(f"    Vehicle max distance: {vehicle.max_distance}km")
                else:
                    print(f"    ✗ Missing vehicle_id or steps")
        
        print()
        print("=" * 70)
        
        return is_valid, message
        
    except Exception as e:
        print(f"✗ Solver failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False, str(e)


def test_multiple_runs(num_runs: int = 5):
    """Run the solver multiple times to check for intermittent failures."""
    print("=" * 70)
    print(f"Running {num_runs} tests to check for intermittent failures")
    print("=" * 70)
    print()
    
    results = []
    for i in range(num_runs):
        print(f"\n{'='*70}")
        print(f"Run {i+1}/{num_runs}")
        print('='*70)
        
        is_valid, message = test_single_scenario()
        results.append((is_valid, message))
        
        if not is_valid:
            print(f"\n✗ Run {i+1} FAILED: {message}")
        else:
            print(f"\n✓ Run {i+1} PASSED")
    
    print()
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    
    passed = sum(1 for valid, _ in results if valid)
    failed = num_runs - passed
    
    print(f"Passed: {passed}/{num_runs}")
    print(f"Failed: {failed}/{num_runs}")
    
    if failed > 0:
        print("\nFailed runs:")
        for i, (valid, msg) in enumerate(results):
            if not valid:
                print(f"  Run {i+1}: {msg}")
    
    print("=" * 70)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test unified solver validation')
    parser.add_argument('--scenario', type=str, help='Scenario file to test')
    parser.add_argument('--runs', type=int, default=1, help='Number of test runs')
    
    args = parser.parse_args()
    
    if args.runs > 1:
        test_multiple_runs(args.runs)
    else:
        test_single_scenario(args.scenario)

