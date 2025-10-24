#!/usr/bin/env python3
"""
Test the multi-strategy fallback mechanism with various scenarios.

This script demonstrates:
1. Perfect solution (100% fulfillment) - no fallback needed
2. Imperfect solution (<100% fulfillment) - fallback triggered
3. Invalid solution - fallback triggered
"""

from robin_logistics import LogisticsEnvironment
from solvers.unified_modular_solver import my_solver
import json
import os


def test_scenario(scenario_name, scenario_file=None, seed=None):
    """Test a single scenario."""
    print("\n" + "=" * 80)
    print(f"TESTING: {scenario_name}")
    print("=" * 80)
    
    env = LogisticsEnvironment()
    
    if scenario_file:
        # Load from file
        with open(scenario_file, 'r') as f:
            scenario_data = json.load(f)
        env.load_scenario(scenario_data)
    else:
        # Generate with seed
        env.generate_new_scenario(seed=seed)
    
    print(f"Scenario: {len(env.orders)} orders, {len(env.warehouses)} warehouses")
    
    # Run solver
    solution = my_solver(env)
    
    # Validate
    print(f"\n{'='*80}")
    print("FINAL VALIDATION")
    print(f"{'='*80}")
    
    is_valid, message, details = env.validate_solution_complete(solution)
    print(f"Valid: {is_valid}")
    print(f"Message: {message}")
    
    if is_valid:
        cost = env.calculate_solution_cost(solution)
        fulfillment = env.get_solution_fulfillment_summary(solution)
        print(f"Cost: {cost:.2f}")
        print(f"Fulfillment Rate: {fulfillment['average_fulfillment_rate']:.1f}%")
        print(f"Orders Fulfilled: {fulfillment['orders_served']}/{fulfillment['total_orders']}")
        print(f"Routes: {len(solution['routes'])}")
        
        return {
            'scenario': scenario_name,
            'valid': True,
            'cost': cost,
            'fulfillment_rate': fulfillment['average_fulfillment_rate'],
            'orders_fulfilled': fulfillment['orders_served'],
            'total_orders': fulfillment['total_orders'],
            'num_routes': len(solution['routes'])
        }
    else:
        print(f"Details: {details}")
        return {
            'scenario': scenario_name,
            'valid': False,
            'message': message
        }


def main():
    """Run all tests."""
    print("=" * 80)
    print("MULTI-STRATEGY FALLBACK MECHANISM TEST SUITE")
    print("=" * 80)
    
    results = []
    
    # Test 1: Standard scenario (should achieve 100% with primary strategy)
    result = test_scenario(
        "Standard Scenario (Seed 42)",
        seed=42
    )
    results.append(result)
    
    # Test 2: Ring distribution (challenging scenario)
    if os.path.exists('test_scenarios/ring_distribution.json'):
        result = test_scenario(
            "Ring Distribution (Challenging)",
            scenario_file='test_scenarios/ring_distribution.json'
        )
        results.append(result)
    
    # Test 3: Another seed
    result = test_scenario(
        "Standard Scenario (Seed 123)",
        seed=123
    )
    results.append(result)
    
    # Print summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"{'Scenario':<40} {'Valid':<8} {'Fulfillment':<12} {'Routes':<8}")
    print("-" * 80)
    
    for r in results:
        if r['valid']:
            print(f"{r['scenario']:<40} {'✓':<8} "
                  f"{r['fulfillment_rate']:>6.1f}% "
                  f"({r['orders_fulfilled']}/{r['total_orders']})  "
                  f"{r['num_routes']:<8}")
        else:
            print(f"{r['scenario']:<40} {'✗':<8} {'INVALID':<12} {'-':<8}")
    
    print("=" * 80)
    
    # Check if all tests passed
    all_valid = all(r['valid'] for r in results)
    if all_valid:
        print("✓ ALL TESTS PASSED - All solutions are valid!")
    else:
        print("✗ SOME TESTS FAILED - Check invalid solutions above")
    
    return all_valid


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)

