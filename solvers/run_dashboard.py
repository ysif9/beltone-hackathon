#!/usr/bin/env python3
"""
Dashboard runner for the Robin Logistics Environment.
 
Launch with: python run_dashboard.py
"""
 
import os
import sys

from hot_bots_solver_article import my_solver

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
 
from robin_logistics import LogisticsEnvironment
 
 
def main():
    env = LogisticsEnvironment()
    env.set_solver(my_solver)
    env.launch_dashboard(port=8502)
    env.run_headless()
 
 
if __name__ == "__main__":
    main()