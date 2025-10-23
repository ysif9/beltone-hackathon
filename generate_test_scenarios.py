#!/usr/bin/env python3
"""
Comprehensive Test Scenario Generator for Robin Logistics Environment

This script generates a diverse set of test scenarios to comprehensively test
solver performance across different conditions including:
- Multiple random seeds for reproducibility
- Edge cases (minimal/maximal complexity, boundary conditions)
- Different difficulty levels and problem sizes
- Custom configurations for specific problem characteristics

All scenarios are saved to disk for consistent benchmarking.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

from robin_logistics import LogisticsEnvironment


class ScenarioGenerator:
    """Generates and manages diverse test scenarios for solver benchmarking."""

    def __init__(self, output_dir: str = "test_scenarios"):
        """Initialize the scenario generator.

        Args:
            output_dir: Directory to save generated scenarios
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.scenarios: List[Dict[str, Any]] = []
        self.metadata: Dict[str, Any] = {
            "generation_timestamp": datetime.now().isoformat(),
            "scenarios": []
        }

    def generate_seed_based_scenarios(self, seeds: List[int]) -> None:
        """Generate scenarios with different random seeds for reproducibility.

        Args:
            seeds: List of random seeds to use
        """
        print("\n" + "="*80)
        print("GENERATING SEED-BASED SCENARIOS")
        print("="*80)

        for seed in seeds:
            print(f"\nGenerating scenario with seed {seed}...")
            env = LogisticsEnvironment()
            env.generate_new_scenario(seed=seed)

            scenario_data = env.export_scenario()
            scenario_info = {
                "name": f"seed_{seed}",
                "type": "seed_based",
                "seed": seed,
                "description": f"Standard scenario with random seed {seed} for reproducibility testing",
                "test_purpose": "Reproducibility and baseline performance",
                "file": f"seed_{seed}.json"
            }

            self._save_scenario(scenario_data, scenario_info)
            print(f"✓ Saved scenario: {scenario_info['name']}")

    def generate_edge_case_scenarios(self) -> None:
        """Generate edge case scenarios (minimal, maximal, boundary conditions)."""
        print("\n" + "="*80)
        print("GENERATING EDGE CASE SCENARIOS")
        print("="*80)

        edge_cases = [
            {
                "name": "minimal_orders",
                "description": "Minimal scenario with very few orders to test basic functionality",
                "test_purpose": "Minimal constraint handling and basic solver correctness",
                "config": {
                    "random_seed": 1001,
                    "num_orders": 5,
                    "sku_percentages": [60, 30, 10],
                    "distance_control": {
                        "radius_km": 5,
                        "density_strategy": "clustered",
                        "clustering_factor": 0.95
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 2},
                            "sku_inventory_percentages": [100, 100, 100]
                        }
                    ]
                }
            },
            {
                "name": "maximal_complexity",
                "description": "Maximum complexity with many orders, vehicles, and warehouses",
                "test_purpose": "Scalability and performance under high load",
                "config": {
                    "random_seed": 1002,
                    "num_orders": 100,
                    "sku_percentages": [33, 33, 34],
                    "distance_control": {
                        "radius_km": 30,
                        "density_strategy": "uniform",
                        "clustering_factor": 0.3
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 5, "MediumTruck": 4, "HeavyTruck": 3},
                            "sku_inventory_percentages": [70, 60, 50]
                        },
                        {
                            "vehicle_counts": {"LightVan": 4, "MediumTruck": 3, "HeavyTruck": 2},
                            "sku_inventory_percentages": [50, 60, 70]
                        },
                        {
                            "vehicle_counts": {"LightVan": 3, "MediumTruck": 2, "HeavyTruck": 1},
                            "sku_inventory_percentages": [40, 50, 60]
                        }
                    ]
                }
            },
            {
                "name": "tight_capacity",
                "description": "Tight vehicle capacity constraints with heavy items",
                "test_purpose": "Capacity constraint handling and vehicle selection",
                "config": {
                    "random_seed": 1003,
                    "num_orders": 30,
                    "sku_percentages": [10, 30, 60],  # More heavy items
                    "distance_control": {
                        "radius_km": 15,
                        "density_strategy": "clustered",
                        "clustering_factor": 0.7
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 1, "MediumTruck": 2},
                            "sku_inventory_percentages": [80, 80, 80]
                        },
                        {
                            "vehicle_counts": {"MediumTruck": 1, "HeavyTruck": 2},
                            "sku_inventory_percentages": [80, 80, 80]
                        }
                    ]
                }
            },
            {
                "name": "limited_inventory",
                "description": "Limited warehouse inventory requiring careful allocation",
                "test_purpose": "Inventory management and multi-warehouse coordination",
                "config": {
                    "random_seed": 1004,
                    "num_orders": 40,
                    "sku_percentages": [40, 35, 25],
                    "distance_control": {
                        "radius_km": 20,
                        "density_strategy": "uniform",
                        "clustering_factor": 0.5
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 3, "MediumTruck": 2},
                            "sku_inventory_percentages": [40, 30, 20]  # Limited stock
                        },
                        {
                            "vehicle_counts": {"LightVan": 2, "MediumTruck": 2},
                            "sku_inventory_percentages": [30, 40, 50]  # Complementary stock
                        }
                    ]
                }
            },
            {
                "name": "sparse_network",
                "description": "Sparse geographic distribution with long distances",
                "test_purpose": "Distance constraint handling and route optimization",
                "config": {
                    "random_seed": 1005,
                    "num_orders": 25,
                    "sku_percentages": [50, 30, 20],
                    "distance_control": {
                        "radius_km": 40,
                        "density_strategy": "ring",
                        "clustering_factor": 0.2
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"MediumTruck": 2, "HeavyTruck": 2},
                            "sku_inventory_percentages": [70, 70, 70]
                        },
                        {
                            "vehicle_counts": {"MediumTruck": 2, "HeavyTruck": 1},
                            "sku_inventory_percentages": [70, 70, 70]
                        }
                    ]
                }
            }
        ]

        for edge_case in edge_cases:
            print(f"\nGenerating edge case: {edge_case['name']}...")
            env = LogisticsEnvironment()
            env.generate_scenario_from_config(edge_case["config"])

            scenario_data = env.export_scenario()
            scenario_info = {
                "name": edge_case["name"],
                "type": "edge_case",
                "description": edge_case["description"],
                "test_purpose": edge_case["test_purpose"],
                "config": edge_case["config"],
                "file": f"{edge_case['name']}.json"
            }

            self._save_scenario(scenario_data, scenario_info)
            print(f"✓ Saved edge case: {scenario_info['name']}")

    def generate_difficulty_level_scenarios(self) -> None:
        """Generate scenarios with varying difficulty levels and problem sizes."""
        print("\n" + "="*80)
        print("GENERATING DIFFICULTY LEVEL SCENARIOS")
        print("="*80)

        difficulty_levels = [
            {
                "name": "easy_small",
                "description": "Easy scenario: small problem size, clustered orders, ample resources",
                "test_purpose": "Basic solver validation and quick testing",
                "config": {
                    "random_seed": 2001,
                    "num_orders": 10,
                    "sku_percentages": [70, 20, 10],  # Mostly light items
                    "distance_control": {
                        "radius_km": 8,
                        "density_strategy": "clustered",
                        "clustering_factor": 0.9
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 4, "MediumTruck": 2},
                            "sku_inventory_percentages": [100, 100, 100]
                        }
                    ]
                }
            },
            {
                "name": "medium_balanced",
                "description": "Medium scenario: balanced problem with moderate constraints",
                "test_purpose": "Standard performance benchmarking",
                "config": {
                    "random_seed": 2002,
                    "num_orders": 50,
                    "sku_percentages": [40, 35, 25],
                    "distance_control": {
                        "radius_km": 15,
                        "density_strategy": "clustered",
                        "clustering_factor": 0.6
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 3, "MediumTruck": 3, "HeavyTruck": 2},
                            "sku_inventory_percentages": [70, 65, 60]
                        },
                        {
                            "vehicle_counts": {"LightVan": 2, "MediumTruck": 2, "HeavyTruck": 1},
                            "sku_inventory_percentages": [60, 65, 70]
                        }
                    ]
                }
            },
            {
                "name": "hard_large",
                "description": "Hard scenario: large problem size with tight constraints",
                "test_purpose": "Stress testing and optimization quality",
                "config": {
                    "random_seed": 2003,
                    "num_orders": 80,
                    "sku_percentages": [25, 35, 40],  # More heavy items
                    "distance_control": {
                        "radius_km": 25,
                        "density_strategy": "uniform",
                        "clustering_factor": 0.4
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 2, "MediumTruck": 3, "HeavyTruck": 2},
                            "sku_inventory_percentages": [50, 55, 60]
                        },
                        {
                            "vehicle_counts": {"LightVan": 2, "MediumTruck": 2, "HeavyTruck": 2},
                            "sku_inventory_percentages": [55, 50, 55]
                        }
                    ]
                }
            }
        ]

        for level in difficulty_levels:
            print(f"\nGenerating difficulty level: {level['name']}...")
            env = LogisticsEnvironment()
            env.generate_scenario_from_config(level["config"])

            scenario_data = env.export_scenario()
            scenario_info = {
                "name": level["name"],
                "type": "difficulty_level",
                "description": level["description"],
                "test_purpose": level["test_purpose"],
                "config": level["config"],
                "file": f"{level['name']}.json"
            }

            self._save_scenario(scenario_data, scenario_info)
            print(f"✓ Saved difficulty level: {scenario_info['name']}")

    def generate_custom_characteristic_scenarios(self) -> None:
        """Generate scenarios testing specific problem characteristics."""
        print("\n" + "="*80)
        print("GENERATING CUSTOM CHARACTERISTIC SCENARIOS")
        print("="*80)

        custom_scenarios = [
            {
                "name": "single_warehouse_multi_vehicle",
                "description": "Single warehouse with diverse vehicle fleet",
                "test_purpose": "Vehicle selection and fleet optimization",
                "config": {
                    "random_seed": 3001,
                    "num_orders": 35,
                    "sku_percentages": [35, 35, 30],
                    "distance_control": {
                        "radius_km": 12,
                        "density_strategy": "clustered",
                        "clustering_factor": 0.7
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 4, "MediumTruck": 4, "HeavyTruck": 3},
                            "sku_inventory_percentages": [100, 100, 100]
                        }
                    ]
                }
            },
            {
                "name": "multi_warehouse_coordination",
                "description": "Multiple warehouses requiring coordination",
                "test_purpose": "Multi-warehouse allocation and coordination",
                "config": {
                    "random_seed": 3002,
                    "num_orders": 45,
                    "sku_percentages": [30, 40, 30],
                    "distance_control": {
                        "radius_km": 18,
                        "density_strategy": "uniform",
                        "clustering_factor": 0.5
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 2, "MediumTruck": 2},
                            "sku_inventory_percentages": [60, 40, 30]
                        },
                        {
                            "vehicle_counts": {"LightVan": 2, "MediumTruck": 2},
                            "sku_inventory_percentages": [30, 60, 40]
                        },
                        {
                            "vehicle_counts": {"MediumTruck": 1, "HeavyTruck": 2},
                            "sku_inventory_percentages": [40, 30, 60]
                        }
                    ]
                }
            },
            {
                "name": "clustered_dense",
                "description": "Highly clustered orders in dense area",
                "test_purpose": "Clustering algorithm efficiency and route consolidation",
                "config": {
                    "random_seed": 3003,
                    "num_orders": 60,
                    "sku_percentages": [45, 35, 20],
                    "distance_control": {
                        "radius_km": 10,
                        "density_strategy": "clustered",
                        "clustering_factor": 0.95
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 3, "MediumTruck": 3},
                            "sku_inventory_percentages": [75, 75, 75]
                        },
                        {
                            "vehicle_counts": {"LightVan": 2, "MediumTruck": 2},
                            "sku_inventory_percentages": [75, 75, 75]
                        }
                    ]
                }
            },
            {
                "name": "uniform_spread",
                "description": "Uniformly distributed orders across wide area",
                "test_purpose": "Geographic optimization and distance minimization",
                "config": {
                    "random_seed": 3004,
                    "num_orders": 40,
                    "sku_percentages": [35, 35, 30],
                    "distance_control": {
                        "radius_km": 35,
                        "density_strategy": "uniform",
                        "clustering_factor": 0.1
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"MediumTruck": 3, "HeavyTruck": 2},
                            "sku_inventory_percentages": [70, 70, 70]
                        },
                        {
                            "vehicle_counts": {"MediumTruck": 2, "HeavyTruck": 2},
                            "sku_inventory_percentages": [70, 70, 70]
                        }
                    ]
                }
            },
            {
                "name": "ring_distribution",
                "description": "Orders distributed in ring pattern around warehouses",
                "test_purpose": "Radial routing and warehouse proximity optimization",
                "config": {
                    "random_seed": 3005,
                    "num_orders": 30,
                    "sku_percentages": [40, 35, 25],
                    "distance_control": {
                        "radius_km": 20,
                        "density_strategy": "ring",
                        "clustering_factor": 0.3
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 3, "MediumTruck": 2},
                            "sku_inventory_percentages": [80, 80, 80]
                        },
                        {
                            "vehicle_counts": {"LightVan": 2, "MediumTruck": 2},
                            "sku_inventory_percentages": [80, 80, 80]
                        }
                    ]
                }
            },
            {
                "name": "imbalanced_sku_demand",
                "description": "Highly imbalanced SKU demand distribution",
                "test_purpose": "SKU allocation and inventory balancing",
                "config": {
                    "random_seed": 3006,
                    "num_orders": 50,
                    "sku_percentages": [70, 20, 10],  # Heavily skewed
                    "distance_control": {
                        "radius_km": 15,
                        "density_strategy": "clustered",
                        "clustering_factor": 0.6
                    },
                    "warehouse_configs": [
                        {
                            "vehicle_counts": {"LightVan": 4, "MediumTruck": 2},
                            "sku_inventory_percentages": [80, 50, 30]
                        },
                        {
                            "vehicle_counts": {"LightVan": 3, "MediumTruck": 2},
                            "sku_inventory_percentages": [50, 80, 60]
                        }
                    ]
                }
            }
        ]

        for scenario in custom_scenarios:
            print(f"\nGenerating custom scenario: {scenario['name']}...")
            env = LogisticsEnvironment()
            env.generate_scenario_from_config(scenario["config"])

            scenario_data = env.export_scenario()
            scenario_info = {
                "name": scenario["name"],
                "type": "custom_characteristic",
                "description": scenario["description"],
                "test_purpose": scenario["test_purpose"],
                "config": scenario["config"],
                "file": f"{scenario['name']}.json"
            }

            self._save_scenario(scenario_data, scenario_info)
            print(f"✓ Saved custom scenario: {scenario_info['name']}")

    def _save_scenario(self, scenario_data: Dict, scenario_info: Dict) -> None:
        """Save scenario data and update metadata.

        Args:
            scenario_data: Full scenario data from env.export_scenario()
            scenario_info: Metadata about the scenario
        """
        # Save scenario data
        scenario_path = self.output_dir / scenario_info["file"]
        with open(scenario_path, 'w') as f:
            json.dump(scenario_data, f, indent=2)

        # Add to metadata
        self.metadata["scenarios"].append(scenario_info)
        self.scenarios.append(scenario_data)

    def save_metadata(self) -> None:
        """Save metadata file with all scenario information."""
        metadata_path = self.output_dir / "scenarios_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)

        print(f"\n✓ Saved metadata to {metadata_path}")

    def generate_summary_report(self) -> str:
        """Generate a summary report of all scenarios.

        Returns:
            Formatted summary report as string
        """
        report = []
        report.append("="*80)
        report.append("TEST SCENARIO GENERATION SUMMARY")
        report.append("="*80)
        report.append(f"\nGeneration Time: {self.metadata['generation_timestamp']}")
        report.append(f"Total Scenarios: {len(self.metadata['scenarios'])}")
        report.append(f"Output Directory: {self.output_dir.absolute()}")

        # Group by type
        by_type = {}
        for scenario in self.metadata["scenarios"]:
            scenario_type = scenario["type"]
            if scenario_type not in by_type:
                by_type[scenario_type] = []
            by_type[scenario_type].append(scenario)

        report.append("\n" + "-"*80)
        report.append("SCENARIOS BY TYPE")
        report.append("-"*80)

        for scenario_type, scenarios in by_type.items():
            report.append(f"\n{scenario_type.upper().replace('_', ' ')} ({len(scenarios)} scenarios):")
            for scenario in scenarios:
                report.append(f"  • {scenario['name']}")
                report.append(f"    Purpose: {scenario['test_purpose']}")
                report.append(f"    File: {scenario['file']}")

        report.append("\n" + "="*80)
        report.append("USAGE INSTRUCTIONS")
        report.append("="*80)
        report.append("\nTo load and test a scenario:")
        report.append("```python")
        report.append("from robin_logistics import LogisticsEnvironment")
        report.append("import json")
        report.append("")
        report.append("# Load scenario")
        report.append("with open('test_scenarios/scenario_name.json', 'r') as f:")
        report.append("    scenario = json.load(f)")
        report.append("")
        report.append("# Create environment and load scenario")
        report.append("env = LogisticsEnvironment()")
        report.append("env.load_scenario(scenario)")
        report.append("")
        report.append("# Run your solver")
        report.append("solution = my_solver(env)")
        report.append("```")
        report.append("\n" + "="*80)

        return "\n".join(report)


def main():
    """Main function to generate all test scenarios."""
    print("="*80)
    print("ROBIN LOGISTICS - COMPREHENSIVE TEST SCENARIO GENERATOR")
    print("="*80)
    print("\nThis script will generate a diverse set of test scenarios including:")
    print("  • Seed-based scenarios for reproducibility")
    print("  • Edge cases (minimal/maximal/boundary conditions)")
    print("  • Difficulty levels (easy/medium/hard)")
    print("  • Custom characteristic scenarios")
    print("\nAll scenarios will be saved to the 'test_scenarios' directory.")
    print("="*80)

    # Create generator
    generator = ScenarioGenerator()

    # Generate seed-based scenarios
    seeds = [42, 123, 456, 789, 1000, 2024, 3141, 5678, 9999]
    generator.generate_seed_based_scenarios(seeds)

    # Generate edge cases
    generator.generate_edge_case_scenarios()

    # Generate difficulty levels
    generator.generate_difficulty_level_scenarios()

    # Generate custom characteristics
    generator.generate_custom_characteristic_scenarios()

    # Save metadata
    generator.save_metadata()

    # Generate and save summary report
    report = generator.generate_summary_report()
    print("\n" + report)

    report_path = generator.output_dir / "SCENARIOS_SUMMARY.txt"
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"\n✓ Summary report saved to {report_path}")

    print("\n" + "="*80)
    print("SCENARIO GENERATION COMPLETE!")
    print("="*80)
    print(f"\nGenerated {len(generator.metadata['scenarios'])} scenarios")
    print(f"Location: {generator.output_dir.absolute()}")
    print("\nYou can now use these scenarios for comprehensive solver testing.")
    print("="*80)


if __name__ == "__main__":
    main()
