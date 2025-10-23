#!/usr/bin/env python3
"""
Test Runner for Generated Scenarios

This script runs a solver against all generated test scenarios and produces
a comprehensive performance report including:
- Solution validity
- Cost metrics
- Fulfillment rates
- Execution time
- Performance across different scenario types

Usage:
    python run_scenario_tests.py [--solver solver_module] [--scenarios scenario1,scenario2,...]
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import sys

from robin_logistics import LogisticsEnvironment


class ScenarioTestRunner:
    """Runs solver tests against multiple scenarios and generates reports."""
    
    def __init__(self, solver_func, scenarios_dir: str = "/home/yousif/PycharmProjects/BeltoneHackathon/test_scenarios"):
        """Initialize the test runner.
        
        Args:
            solver_func: The solver function to test
            scenarios_dir: Directory containing scenario files
        """
        self.solver_func = solver_func
        self.scenarios_dir = Path(scenarios_dir)
        self.results: List[Dict[str, Any]] = []
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """Load scenarios metadata."""
        metadata_path = self.scenarios_dir / "scenarios_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                return json.load(f)
        return {"scenarios": []}
    
    def load_scenario(self, scenario_file: str) -> Tuple[LogisticsEnvironment, Dict]:
        """Load a scenario from file.
        
        Args:
            scenario_file: Name of the scenario file
            
        Returns:
            Tuple of (environment, scenario_info)
        """
        scenario_path = self.scenarios_dir / scenario_file
        with open(scenario_path, 'r') as f:
            scenario_data = json.load(f)
        
        env = LogisticsEnvironment()
        env.load_scenario(scenario_data)
        
        # Find scenario info from metadata
        scenario_info = None
        for info in self.metadata.get("scenarios", []):
            if info["file"] == scenario_file:
                scenario_info = info
                break
        
        return env, scenario_info
    
    def run_single_scenario(self, scenario_file: str) -> Dict[str, Any]:
        """Run solver on a single scenario and collect metrics.
        
        Args:
            scenario_file: Name of the scenario file
            
        Returns:
            Dictionary with test results
        """
        print(f"\n{'='*80}")
        print(f"Testing: {scenario_file}")
        print(f"{'='*80}")
        
        # Load scenario
        env, scenario_info = self.load_scenario(scenario_file)
        
        result = {
            "scenario_file": scenario_file,
            "scenario_name": scenario_info["name"] if scenario_info else scenario_file,
            "scenario_type": scenario_info["type"] if scenario_info else "unknown",
            "test_purpose": scenario_info["test_purpose"] if scenario_info else "N/A",
            "timestamp": datetime.now().isoformat()
        }
        
        # Get scenario statistics
        result["scenario_stats"] = {
            "num_orders": len(env.get_all_order_ids()),
            "num_vehicles": len(env.get_all_vehicles()),
            "num_warehouses": len(env.warehouses),
            "num_skus": len(env.skus)
        }
        
        # Run solver and measure time
        try:
            start_time = time.time()
            solution = self.solver_func(env)
            execution_time = time.time() - start_time
            
            result["execution_time_seconds"] = round(execution_time, 3)
            result["solver_success"] = True
            
            # Validate solution
            try:
                validation_result = env.validate_solution_complete(solution)
                # Handle both 2-tuple and 3-tuple returns
                if len(validation_result) == 2:
                    is_valid, message = validation_result
                else:
                    is_valid, message = validation_result[0], validation_result[1]

                result["solution_valid"] = is_valid
                result["validation_message"] = message
                
                if is_valid:
                    # Calculate metrics
                    cost = env.calculate_solution_cost(solution)
                    cost_breakdown = env.metrics_calculator.calculate_cost_breakdown(solution)
                    fulfillment = env.get_solution_fulfillment_summary(solution)
                    stats = env.get_solution_statistics(solution)
                    
                    result["total_cost"] = round(cost, 2)
                    result["fixed_cost"] = round(cost_breakdown["fixed_cost_total"], 2)
                    result["variable_cost"] = round(cost_breakdown["variable_cost_total"], 2)
                    # Use correct keys from fulfillment summary
                    result["fulfillment_rate"] = round(fulfillment.get("average_fulfillment_rate", 0), 2)
                    result["orders_fulfilled"] = fulfillment.get("fully_fulfilled_orders", 0)
                    result["orders_total"] = fulfillment.get("total_orders", 0)
                    result["num_routes"] = len(solution.get("routes", []))
                    result["vehicles_used"] = stats.get("vehicles_used", 0)
                    
                    print(f"✅ VALID - Cost: {result['total_cost']}, Fulfillment: {result['fulfillment_rate']}%")
                else:
                    print(f"❌ INVALID - {message}")
                    
            except Exception as e:
                result["solution_valid"] = False
                result["validation_message"] = f"Validation error: {str(e)}"
                print(f"❌ VALIDATION ERROR - {str(e)}")
                
        except Exception as e:
            result["solver_success"] = False
            result["error_message"] = str(e)
            print(f"❌ SOLVER ERROR - {str(e)}")
        
        return result
    
    def run_all_scenarios(self, scenario_filter: Optional[List[str]] = None) -> None:
        """Run solver on all scenarios.
        
        Args:
            scenario_filter: Optional list of scenario names to run (if None, runs all)
        """
        print("="*80)
        print("SCENARIO TEST RUNNER")
        print("="*80)
        print(f"Solver: {self.solver_func.__name__}")
        print(f"Scenarios Directory: {self.scenarios_dir.absolute()}")
        
        # Get list of scenarios to test
        if scenario_filter:
            scenario_files = [f"{name}.json" for name in scenario_filter]
        else:
            scenario_files = [info["file"] for info in self.metadata.get("scenarios", [])]
        
        print(f"Total Scenarios to Test: {len(scenario_files)}")
        print("="*80)
        
        # Run tests
        for scenario_file in scenario_files:
            result = self.run_single_scenario(scenario_file)
            self.results.append(result)
        
        # Generate report
        self.generate_report()
    
    def generate_report(self) -> str:
        """Generate comprehensive test report.
        
        Returns:
            Formatted report as string
        """
        report = []
        report.append("\n" + "="*80)
        report.append("TEST RESULTS SUMMARY")
        report.append("="*80)
        
        # Overall statistics
        total_tests = len(self.results)
        successful_runs = sum(1 for r in self.results if r.get("solver_success", False))
        valid_solutions = sum(1 for r in self.results if r.get("solution_valid", False))
        
        report.append(f"\nTotal Tests: {total_tests}")
        report.append(f"Successful Runs: {successful_runs}/{total_tests} ({100*successful_runs/total_tests:.1f}%)")
        report.append(f"Valid Solutions: {valid_solutions}/{total_tests} ({100*valid_solutions/total_tests:.1f}%)")
        
        # Performance metrics for valid solutions
        valid_results = [r for r in self.results if r.get("solution_valid", False)]
        if valid_results:
            avg_cost = sum(r["total_cost"] for r in valid_results) / len(valid_results)
            avg_fulfillment = sum(r["fulfillment_rate"] for r in valid_results) / len(valid_results)
            avg_time = sum(r["execution_time_seconds"] for r in valid_results) / len(valid_results)
            
            report.append(f"\nAverage Cost: {avg_cost:.2f}")
            report.append(f"Average Fulfillment: {avg_fulfillment:.2f}%")
            report.append(f"Average Execution Time: {avg_time:.3f}s")
        
        # Results by scenario type
        by_type = {}
        for result in self.results:
            scenario_type = result.get("scenario_type", "unknown")
            if scenario_type not in by_type:
                by_type[scenario_type] = []
            by_type[scenario_type].append(result)
        
        report.append("\n" + "-"*80)
        report.append("RESULTS BY SCENARIO TYPE")
        report.append("-"*80)
        
        for scenario_type, results in by_type.items():
            valid_count = sum(1 for r in results if r.get("solution_valid", False))
            report.append(f"\n{scenario_type.upper().replace('_', ' ')} ({len(results)} scenarios):")
            report.append(f"  Valid Solutions: {valid_count}/{len(results)}")
            
            valid_type_results = [r for r in results if r.get("solution_valid", False)]
            if valid_type_results:
                avg_cost = sum(r["total_cost"] for r in valid_type_results) / len(valid_type_results)
                avg_fulfillment = sum(r["fulfillment_rate"] for r in valid_type_results) / len(valid_type_results)
                report.append(f"  Avg Cost: {avg_cost:.2f}")
                report.append(f"  Avg Fulfillment: {avg_fulfillment:.2f}%")
        
        # Detailed results
        report.append("\n" + "-"*80)
        report.append("DETAILED RESULTS")
        report.append("-"*80)
        
        for result in self.results:
            report.append(f"\n{result['scenario_name']}:")
            report.append(f"  Type: {result['scenario_type']}")
            report.append(f"  Purpose: {result['test_purpose']}")
            
            if result.get("solver_success", False):
                if result.get("solution_valid", False):
                    report.append(f"  ✅ VALID")
                    report.append(f"  Cost: {result['total_cost']:.2f} (Fixed: {result['fixed_cost']:.2f}, Variable: {result['variable_cost']:.2f})")
                    report.append(f"  Fulfillment: {result['fulfillment_rate']:.2f}% ({result['orders_fulfilled']}/{result['orders_total']} orders)")
                    report.append(f"  Routes: {result['num_routes']}, Vehicles Used: {result['vehicles_used']}")
                    report.append(f"  Execution Time: {result['execution_time_seconds']:.3f}s")
                else:
                    report.append(f"  ❌ INVALID: {result.get('validation_message', 'Unknown error')}")
            else:
                report.append(f"  ❌ SOLVER ERROR: {result.get('error_message', 'Unknown error')}")
        
        report.append("\n" + "="*80)
        
        report_text = "\n".join(report)
        print(report_text)
        
        return report_text
    
    def save_results(self, output_file: str = "test_results.json") -> None:
        """Save detailed results to JSON file.
        
        Args:
            output_file: Path to output file
        """
        output_path = Path(output_file)
        with open(output_path, 'w') as f:
            json.dump({
                "test_run_timestamp": datetime.now().isoformat(),
                "solver": self.solver_func.__name__,
                "results": self.results
            }, f, indent=2)
        
        print(f"\n✓ Detailed results saved to {output_path.absolute()}")


def main():
    """Main function to run scenario tests."""
    parser = argparse.ArgumentParser(description="Run solver tests against generated scenarios")
    parser.add_argument("--solver", default="solver", help="Solver module name (default: solver)")
    parser.add_argument("--scenarios", help="Comma-separated list of scenario names to test (default: all)")
    parser.add_argument("--output", default="test_results.json", help="Output file for results")
    
    args = parser.parse_args()
    
    # Import solver
    try:
        solver_module = __import__(args.solver)
        solver_func = getattr(solver_module, "my_solver", None) or getattr(solver_module, "solver")
    except Exception as e:
        print(f"Error importing solver: {e}")
        sys.exit(1)
    
    # Parse scenario filter
    scenario_filter = None
    if args.scenarios:
        scenario_filter = [s.strip() for s in args.scenarios.split(",")]
    
    # Run tests
    runner = ScenarioTestRunner(solver_func)
    runner.run_all_scenarios(scenario_filter)
    runner.save_results(args.output)


if __name__ == "__main__":
    main()

