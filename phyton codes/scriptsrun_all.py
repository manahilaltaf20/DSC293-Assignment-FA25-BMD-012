import subprocess
import sys
import os

scripts = [
    "scenario_01_supermarket.py",
    "scenario_02_cafeteria.py",
    "scenario_03_ecommerce.py",
    "scenario_04_stocks.py",
    "scenario_05_households.py",
]

script_dir = os.path.dirname(os.path.abspath(__file__))

for s in scripts:
    path = os.path.join(script_dir, s)
    print(f"\n>>> Running {s} ...")
    subprocess.run([sys.executable, path], check=True)

print("\nAll 5 scenarios executed successfully! Cleaned CSVs, tables, and charts are saved.")