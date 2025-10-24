#!/usr/bin/env python3
"""
Solver Performance Comparison Tool

This script compares the performance of two solvers across multiple test scenarios,
providing detailed analysis of costs, fulfillment rates, execution times, and other metrics.
"""

import json
from pathlib import Path
from typing import Dict, List, Any

def load_results(file_path: str) -> Dict[str, Any]:
    """Load test results from JSON file."""
    with open(file_path, 'r') as f:
        return json.load(f)

def create_comparison_dataframe(baseline_results: Dict, solver_results: Dict) -> List[Dict]:
    """Create a DataFrame comparing results from both solvers."""
    
    # Extract results lists
    baseline_data = baseline_results['results']
    solver_data = solver_results['results']
    
    # Create comparison records
    comparison_data = []
    
    for baseline, solver in zip(baseline_data, solver_data):
        # Ensure we're comparing the same scenario
        assert baseline['scenario_file'] == solver['scenario_file'], \
            f"Scenario mismatch: {baseline['scenario_file']} vs {solver['scenario_file']}"
        
        record = {
            'scenario': baseline['scenario_name'],
            'scenario_type': baseline['scenario_type'],
            'test_purpose': baseline['test_purpose'],
            'num_orders': baseline['scenario_stats']['num_orders'],
            'num_vehicles': baseline['scenario_stats']['num_vehicles'],
            'num_warehouses': baseline['scenario_stats']['num_warehouses'],
            
            # Baseline metrics
            'baseline_cost': baseline['total_cost'],
            'baseline_fixed_cost': baseline['fixed_cost'],
            'baseline_variable_cost': baseline['variable_cost'],
            'baseline_fulfillment': baseline['fulfillment_rate'],
            'baseline_orders_fulfilled': baseline['orders_fulfilled'],
            'baseline_routes': baseline['num_routes'],
            'baseline_time': baseline['execution_time_seconds'],
            
            # Hot Bots Solver 5 metrics
            'improved_cost': solver['total_cost'],
            'improved_fixed_cost': solver['fixed_cost'],
            'improved_variable_cost': solver['variable_cost'],
            'improved_fulfillment': solver['fulfillment_rate'],
            'improved_orders_fulfilled': solver['orders_fulfilled'],
            'improved_routes': solver['num_routes'],
            'improved_time': solver['execution_time_seconds'],
        }
        
        # Calculate differences and ratios
        record['cost_difference'] = solver['total_cost'] - baseline['total_cost']
        record['cost_ratio'] = solver['total_cost'] / baseline['total_cost'] if baseline['total_cost'] > 0 else float('inf')
        record['fulfillment_difference'] = solver['fulfillment_rate'] - baseline['fulfillment_rate']
        record['time_difference'] = solver['execution_time_seconds'] - baseline['execution_time_seconds']
        record['time_ratio'] = solver['execution_time_seconds'] / baseline['execution_time_seconds'] if baseline['execution_time_seconds'] > 0 else float('inf')
        record['routes_difference'] = solver['num_routes'] - baseline['num_routes']
        
        comparison_data.append(record)

    return comparison_data

def print_summary_statistics(data: List[Dict]):
    """Print summary statistics comparing both solvers."""
    
    print("=" * 100)
    print("SOLVER PERFORMANCE COMPARISON SUMMARY")
    print("=" * 100)
    
    print(f"\nTotal Scenarios Tested: {len(data)}")

    # Overall averages
    print("\n" + "-" * 80)
    print("OVERALL PERFORMANCE AVERAGES")
    print("-" * 80)

    baseline_avg_cost = sum(d['baseline_cost'] for d in data) / len(data)
    improved_avg_cost = sum(d['improved_cost'] for d in data) / len(data)
    baseline_avg_fulfillment = sum(d['baseline_fulfillment'] for d in data) / len(data)
    improved_avg_fulfillment = sum(d['improved_fulfillment'] for d in data) / len(data)
    baseline_avg_time = sum(d['baseline_time'] for d in data) / len(data)
    improved_avg_time = sum(d['improved_time'] for d in data) / len(data)
    
    print(f"{'Metric':<25} {'Baseline':<15} {'improved':<15} {'Difference':<15} {'% Change':<15}")
    print("-" * 85)
    print(f"{'Average Cost':<25} {baseline_avg_cost:<15.2f} {improved_avg_cost:<15.2f} {improved_avg_cost - baseline_avg_cost:<15.2f} {((improved_avg_cost / baseline_avg_cost - 1) * 100):<15.1f}%")
    print(f"{'Average Fulfillment':<25} {baseline_avg_fulfillment:<15.1f}% {improved_avg_fulfillment:<15.1f}% {improved_avg_fulfillment - baseline_avg_fulfillment:<15.1f}% {((improved_avg_fulfillment / baseline_avg_fulfillment - 1) * 100):<15.1f}%")
    print(f"{'Average Exec Time':<25} {baseline_avg_time:<15.3f}s {improved_avg_time:<15.3f}s {improved_avg_time - baseline_avg_time:<15.3f}s {((improved_avg_time / baseline_avg_time - 1) * 100):<15.1f}%")
    
    # Performance by scenario type
    print("\n" + "-" * 80)
    print("PERFORMANCE BY SCENARIO TYPE")
    print("-" * 80)

    scenario_types = set(d['scenario_type'] for d in data)
    for scenario_type in scenario_types:
        type_data = [d for d in data if d['scenario_type'] == scenario_type]
        print(f"\n{scenario_type.upper().replace('_', ' ')} ({len(type_data)} scenarios):")

        baseline_cost = sum(d['baseline_cost'] for d in type_data) / len(type_data)
        improved_cost = sum(d['improved_cost'] for d in type_data) / len(type_data)
        baseline_fulfillment = sum(d['baseline_fulfillment'] for d in type_data) / len(type_data)
        improved_fulfillment = sum(d['improved_fulfillment'] for d in type_data) / len(type_data)
        baseline_time = sum(d['baseline_time'] for d in type_data) / len(type_data)
        improved_time = sum(d['improved_time'] for d in type_data) / len(type_data)

        print(f"  Cost:        Baseline: {baseline_cost:.2f}, improved: {improved_cost:.2f} ({((improved_cost/baseline_cost-1)*100):+.1f}%)")
        print(f"  Fulfillment: Baseline: {baseline_fulfillment:.1f}%, improved: {improved_fulfillment:.1f}% ({improved_fulfillment-baseline_fulfillment:+.1f}%)")
        print(f"  Exec Time:   Baseline: {baseline_time:.3f}s, improved: {improved_time:.3f}s ({((improved_time/baseline_time-1)*100):+.1f}%)")

def print_detailed_comparison(data: List[Dict]):
    """Print detailed scenario-by-scenario comparison."""
    
    print("\n" + "-" * 120)
    print("DETAILED SCENARIO COMPARISON")
    print("-" * 120)
    
    print(f"{'Scenario':<25} {'Type':<15} {'Cost Δ':<10} {'Fulfill Δ':<12} {'Time Δ':<10} {'Routes Δ':<10} {'Winner':<10}")
    print("-" * 120)
    
    for row in data:
        cost_delta = row['cost_difference']
        fulfill_delta = row['fulfillment_difference']
        time_delta = row['time_difference']
        routes_delta = row['routes_difference']
        
        # Determine winner based on multiple criteria
        cost_winner = "Baseline" if cost_delta > 0 else "improved"
        fulfill_winner = "improved" if fulfill_delta > 0 else "Baseline"
        time_winner = "improved" if time_delta < 0 else "Baseline"
        
        # Overall winner (prioritize fulfillment, then cost, then time)
        if abs(fulfill_delta) > 5:  # Significant fulfillment difference
            overall_winner = fulfill_winner
        elif abs(cost_delta) > 100:  # Significant cost difference
            overall_winner = cost_winner
        else:
            overall_winner = time_winner
        
        print(f"{row['scenario']:<25} {row['scenario_type']:<15} {cost_delta:<10.0f} {fulfill_delta:<12.1f}% {time_delta:<10.3f}s {routes_delta:<10} {overall_winner:<10}")

def main():
    """Main function to run the comparison."""
    
    # Load results
    baseline_results = load_results('results/test_results_21.json')
    improved_results = load_results('solvers/test_results_37.json')
    
    # Create comparison data
    data = create_comparison_dataframe(baseline_results, improved_results)

    # Print analysis
    print_summary_statistics(data)
    print_detailed_comparison(data)

    # Save detailed comparison to CSV
    import csv
    with open('solver_comparison.csv', 'w', newline='') as csvfile:
        if data:
            fieldnames = data[0].keys()
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
    print(f"\n✓ Detailed comparison saved to solver_comparison.csv")
    
    # Key insights
    print("\n" + "=" * 100)
    print("KEY INSIGHTS")
    print("=" * 100)
    
    cost_wins = len([d for d in data if d['cost_difference'] < 0])
    fulfillment_wins = len([d for d in data if d['fulfillment_difference'] > 0])
    time_wins = len([d for d in data if d['time_difference'] < 0])

    print(f"philo vs Baseline:")
    print(f"  • Lower cost in {cost_wins}/{len(data)} scenarios ({cost_wins/len(data)*100:.1f}%)")
    print(f"  • Higher fulfillment in {fulfillment_wins}/{len(data)} scenarios ({fulfillment_wins/len(data)*100:.1f}%)")
    print(f"  • Faster execution in {time_wins}/{len(data)} scenarios ({time_wins/len(data)*100:.1f}%)")

    avg_cost_change = sum(d['cost_difference'] for d in data) / len(data)
    avg_fulfillment_change = sum(d['fulfillment_difference'] for d in data) / len(data)
    avg_time_change = sum(d['time_difference'] for d in data) / len(data)
    baseline_avg_cost = sum(d['baseline_cost'] for d in data) / len(data)
    baseline_avg_time = sum(d['baseline_time'] for d in data) / len(data)

    print(f"\nAverage Changes:")
    print(f"  • Cost: {avg_cost_change:+.2f} ({(avg_cost_change/baseline_avg_cost*100):+.1f}%)")
    print(f"  • Fulfillment: {avg_fulfillment_change:+.1f}%")
    print(f"  • Execution Time: {avg_time_change:+.3f}s ({(avg_time_change/baseline_avg_time*100):+.1f}%)")

if __name__ == "__main__":
    main()
