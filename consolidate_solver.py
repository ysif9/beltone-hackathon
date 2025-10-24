#!/usr/bin/env python3
"""
Script to consolidate all Python files from the /solver directory into a single submission file.

This script:
1. Reads all .py files from the /solver directory
2. Merges them into a single Python file while:
   - Removing duplicate imports
   - Preserving the logical order and dependencies between modules
   - Maintaining all class definitions, functions, and executable code
   - Removing any relative imports and resolving them appropriately
3. Outputs the consolidated code to submission.py
"""

import os
import re
from pathlib import Path
from typing import List, Set, Tuple


def normalize_import(import_line: str) -> str:
    """Normalize an import line for deduplication."""
    return import_line.strip()


def merge_imports(import_lines: List[str]) -> List[str]:
    """Merge and deduplicate import lines intelligently."""
    # Group imports by type
    from_imports = {}  # module -> set of items
    simple_imports = set()

    for line in import_lines:
        stripped = line.strip()
        if stripped.startswith('from '):
            # Parse "from X import Y, Z"
            match = re.match(r'from\s+(\S+)\s+import\s+(.+)', stripped)
            if match:
                module = match.group(1)
                items = match.group(2)
                if module not in from_imports:
                    from_imports[module] = set()
                # Split items and clean them
                for item in items.split(','):
                    from_imports[module].add(item.strip())
        elif stripped.startswith('import '):
            simple_imports.add(stripped)

    # Reconstruct imports
    result = []

    # Add simple imports
    for imp in sorted(simple_imports):
        result.append(imp)

    # Add from imports
    for module in sorted(from_imports.keys()):
        items = sorted(from_imports[module])
        result.append(f"from {module} import {', '.join(items)}")

    return result


def extract_imports_and_code(file_path: str) -> Tuple[List[str], List[str], str]:
    """
    Extract imports and code from a Python file.

    Returns:
        Tuple of (standard_imports, third_party_imports, code_without_imports)
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    lines = content.split('\n')
    standard_imports = []
    third_party_imports = []
    code_lines = []

    # Standard library modules
    stdlib_modules = {
        'collections', 'dataclasses', 'functools', 'heapq', 'itertools',
        'math', 'time', 'typing', 'os', 'sys', 're', 'json', 'copy'
    }

    in_docstring = False
    docstring_char = None
    skip_next = False

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Handle docstrings
        if '"""' in line or "'''" in line:
            if not in_docstring:
                in_docstring = True
                docstring_char = '"""' if '"""' in line else "'''"
                # Check if docstring closes on same line
                if line.count(docstring_char) >= 2:
                    in_docstring = False
                code_lines.append(line)
                continue
            else:
                in_docstring = False
                code_lines.append(line)
                continue

        if in_docstring:
            code_lines.append(line)
            continue

        # Skip relative imports from solver package
        if stripped.startswith('from solver import') or stripped.startswith('from .'):
            continue

        # Handle imports
        if stripped.startswith('import ') or stripped.startswith('from '):
            # Extract the module name
            if stripped.startswith('from '):
                match = re.match(r'from\s+(\S+)', stripped)
                if match:
                    module = match.group(1).split('.')[0]
                else:
                    module = None
            else:
                match = re.match(r'import\s+(\S+)', stripped)
                if match:
                    module = match.group(1).split('.')[0]
                else:
                    module = None

            # Categorize import
            if module in stdlib_modules:
                standard_imports.append(line)
            else:
                third_party_imports.append(line)
        else:
            code_lines.append(line)

    code = '\n'.join(code_lines)
    return standard_imports, third_party_imports, code


def consolidate_solver_files(solver_dir: str, output_file: str):
    """
    Consolidate all Python files from solver directory into a single file.

    Args:
        solver_dir: Path to the solver directory
        output_file: Path to the output submission file
    """
    # Define the order of files based on dependencies
    file_order = [
        'config.py',
        'utils.py',
        'solver21.py',
        'distance.py',
        'initilization.py',
        'clustering.py',
        'perturbation.py',
        'construction.py',
        'optimization.py',
        'improvement.py',
        'evaluation.py',
        'selection.py',
        'main.py',
    ]

    all_standard_imports = []
    all_third_party_imports = []
    all_code_sections = []

    print("Processing files...")

    for filename in file_order:
        file_path = os.path.join(solver_dir, filename)

        if not os.path.exists(file_path):
            print(f"  Warning: {filename} not found, skipping...")
            continue

        print(f"  Processing {filename}...")
        std_imports, third_imports, code = extract_imports_and_code(file_path)

        # Collect imports
        all_standard_imports.extend(std_imports)
        all_third_party_imports.extend(third_imports)

        # Add code section with header
        if code.strip():
            section_header = f"\n\n{'#' * 80}\n# {filename.upper()}\n{'#' * 80}\n"
            all_code_sections.append(section_header + code)

    # Merge and deduplicate imports
    print("\nMerging and deduplicating imports...")
    all_standard_imports = merge_imports(all_standard_imports)
    all_third_party_imports = merge_imports(all_third_party_imports)
    
    # Build the final consolidated file
    print(f"\nBuilding consolidated file: {output_file}")

    with open(output_file, 'w', encoding='utf-8') as f:
        # Write header
        f.write('#!/usr/bin/env python3\n')
        f.write('"""\n')
        f.write('Consolidated VRP Solver - Single File Submission\n')
        f.write('Auto-generated from /solver directory\n')
        f.write('\n')
        f.write('This file contains all the solver logic consolidated into a single file.\n')
        f.write('All relative imports have been resolved and duplicate imports removed.\n')
        f.write('"""\n\n')

        # Write standard library imports
        if all_standard_imports:
            f.write('# Standard library imports\n')
            for imp in all_standard_imports:
                f.write(imp + '\n')
            f.write('\n')

        # Write third-party imports
        if all_third_party_imports:
            f.write('# Third-party imports\n')
            for imp in all_third_party_imports:
                f.write(imp + '\n')
            f.write('\n')

        # Write global cache variable (used in distance.py)
        f.write('# Global cache for order weight/volume calculations\n')
        f.write('_order_weight_volume_cache = {}\n')
        f.write('\n')

        # Write all code sections
        for section in all_code_sections:
            f.write(section)
            f.write('\n')
    
    print(f"\n✓ Consolidation complete!")
    print(f"  Output file: {output_file}")
    print(f"  Total imports: {len(all_standard_imports) + len(all_third_party_imports)}")
    print(f"  Files merged: {len(all_code_sections)}")


def main():
    """Main entry point."""
    # Get the script directory
    script_dir = Path(__file__).parent
    solver_dir = script_dir / 'solver'
    output_file = script_dir / 'submission.py'
    
    if not solver_dir.exists():
        print(f"Error: Solver directory not found at {solver_dir}")
        return 1
    
    print("=" * 80)
    print("SOLVER CONSOLIDATION SCRIPT")
    print("=" * 80)
    print(f"Source directory: {solver_dir}")
    print(f"Output file: {output_file}")
    print()
    
    consolidate_solver_files(str(solver_dir), str(output_file))
    
    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)
    
    return 0


if __name__ == '__main__':
    exit(main())

