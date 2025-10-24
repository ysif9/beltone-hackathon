#!/usr/bin/env python3
"""
Analyze test results and compare against all previous results to identify improvement opportunities.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict

def load_results(filepath: str) -> Dict:
    """Load results from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def compare_results():
    """Compare current results against all previous results."""
    
    # Load all result files
    current = load_results('results/test_results_27.json')
    previous_files = [
        'results/hot_bots_solver_5_results.json',
        'results/test_results_10.json',
        'results/test_results_11.json',
        'results/test_results_13.json',
        'results/test_results_18.json'
    ]
    
    previous_results = {}
    for filepath in previous_files:
        name = Path(filepath).stem
        previous_results[name] = load_results(filepath)
    
    # Organize results by scenario
    scenarios = {}
    
    # Add current results
    for result in current['results']:
        scenario_name = result['scenario_name']
        if scenario_name not in scenarios:
            scenarios[scenario_name] = {
                'current': result,
                'previous': []
            }
        else:
            scenarios[scenario_name]['current'] = result
    
    # Add previous results
    for solver_name, data in previous_results.items():
        for result in data['results']:
            scenario_name = result['scenario_name']
            if scenario_name in scenarios:
                scenarios[scenario_name]['previous'].append({
                    'solver': solver_name,
                    'result': result
                })
    
    # Find improvement opportunities
    improvements = []
    
    for scenario_name, data in scenarios.items():
        current_result = data['current']
        current_cost = current_result['total_cost']
        current_fulfillment = current_result['fulfillment_rate']
        
        # Find best previous results
        best_cost = current_cost
        best_cost_solver = None
        best_cost_result = None
        
        best_fulfillment = current_fulfillment
        best_fulfillment_solver = None
        best_fulfillment_result = None
        
        for prev in data['previous']:
            prev_result = prev['result']
            prev_cost = prev_result['total_cost']
            prev_fulfillment = prev_result['fulfillment_rate']
            
            # Check if previous had better cost (lower is better)
            if prev_cost < best_cost:
                best_cost = prev_cost
                best_cost_solver = prev['solver']
                best_cost_result = prev_result
            
            # Check if previous had better fulfillment (higher is better)
            if prev_fulfillment > best_fulfillment:
                best_fulfillment = prev_fulfillment
                best_fulfillment_solver = prev['solver']
                best_fulfillment_result = prev_result
        
        # Record improvements
        if best_cost_solver:
            improvements.append({
                'scenario': scenario_name,
                'type': 'cost',
                'current_value': current_cost,
                'best_value': best_cost,
                'improvement': current_cost - best_cost,
                'improvement_pct': ((current_cost - best_cost) / best_cost) * 100,
                'solver': best_cost_solver,
                'current_result': current_result,
                'best_result': best_cost_result
            })
        
        if best_fulfillment_solver and best_fulfillment_solver != best_cost_solver:
            improvements.append({
                'scenario': scenario_name,
                'type': 'fulfillment',
                'current_value': current_fulfillment,
                'best_value': best_fulfillment,
                'improvement': best_fulfillment - current_fulfillment,
                'improvement_pct': ((best_fulfillment - current_fulfillment) / best_fulfillment) * 100,
                'solver': best_fulfillment_solver,
                'current_result': current_result,
                'best_result': best_fulfillment_result
            })
    
    # Sort by improvement magnitude
    improvements.sort(key=lambda x: abs(x['improvement_pct']), reverse=True)
    
    # Print detailed analysis
    print("=" * 100)
    print("COMPREHENSIVE RESULTS COMPARISON ANALYSIS")
    print("=" * 100)
    print()
    
    # Group by scenario type
    by_type = defaultdict(list)
    for imp in improvements:
        scenario_type = imp['current_result']['scenario_type']
        by_type[scenario_type].append(imp)
    
    for scenario_type, type_improvements in by_type.items():
        if not type_improvements:
            continue
            
        print(f"\n{'=' * 100}")
        print(f"SCENARIO TYPE: {scenario_type.upper()}")
        print(f"{'=' * 100}\n")
        
        for imp in type_improvements:
            print(f"Scenario: {imp['scenario']}")
            print(f"Metric: {imp['type'].upper()}")
            print(f"Current: {imp['current_value']:.2f}")
            print(f"Best Previous: {imp['best_value']:.2f} (from {imp['solver']})")
            print(f"Gap: {imp['improvement']:.2f} ({imp['improvement_pct']:.1f}%)")
            print()
            
            # Detailed comparison
            curr = imp['current_result']
            best = imp['best_result']
            
            print("  Detailed Comparison:")
            print(f"    Fixed Cost:      Current={curr['fixed_cost']:.0f}  Best={best['fixed_cost']:.0f}  Diff={curr['fixed_cost']-best['fixed_cost']:.0f}")
            print(f"    Variable Cost:   Current={curr['variable_cost']:.2f}  Best={best['variable_cost']:.2f}  Diff={curr['variable_cost']-best['variable_cost']:.2f}")
            print(f"    Fulfillment:     Current={curr['fulfillment_rate']:.1f}%  Best={best['fulfillment_rate']:.1f}%  Diff={curr['fulfillment_rate']-best['fulfillment_rate']:.1f}%")
            print(f"    Orders Fulfilled: Current={curr['orders_fulfilled']}/{curr['orders_total']}  Best={best['orders_fulfilled']}/{best['orders_total']}")
            print(f"    Num Routes:      Current={curr['num_routes']}  Best={best['num_routes']}  Diff={curr['num_routes']-best['num_routes']}")
            print(f"    Execution Time:  Current={curr['execution_time_seconds']:.3f}s  Best={best['execution_time_seconds']:.3f}s")
            print()
            print("-" * 100)
            print()
    
    # Summary statistics
    print("\n" + "=" * 100)
    print("SUMMARY STATISTICS")
    print("=" * 100)
    print()
    
    cost_improvements = [imp for imp in improvements if imp['type'] == 'cost']
    fulfillment_improvements = [imp for imp in improvements if imp['type'] == 'fulfillment']
    
    print(f"Total scenarios with cost regression: {len(cost_improvements)}")
    if cost_improvements:
        avg_cost_gap = sum(imp['improvement_pct'] for imp in cost_improvements) / len(cost_improvements)
        max_cost_gap = max(cost_improvements, key=lambda x: x['improvement_pct'])
        print(f"  Average cost gap: {avg_cost_gap:.1f}%")
        print(f"  Worst scenario: {max_cost_gap['scenario']} ({max_cost_gap['improvement_pct']:.1f}%)")
    
    print(f"\nTotal scenarios with fulfillment regression: {len(fulfillment_improvements)}")
    if fulfillment_improvements:
        avg_fulfillment_gap = sum(imp['improvement_pct'] for imp in fulfillment_improvements) / len(fulfillment_improvements)
        max_fulfillment_gap = max(fulfillment_improvements, key=lambda x: x['improvement_pct'])
        print(f"  Average fulfillment gap: {avg_fulfillment_gap:.1f}%")
        print(f"  Worst scenario: {max_fulfillment_gap['scenario']} ({max_fulfillment_gap['improvement_pct']:.1f}%)")
    
    return improvements

if __name__ == '__main__':
    improvements = compare_results()

