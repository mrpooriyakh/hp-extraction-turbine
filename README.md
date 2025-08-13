# CHP System — Extraction Steam Turbine (Python)

This repository contains a thermodynamic **Combined Heat & Power (CHP)** model with an extraction steam turbine and reheater, implemented in Python.

- Core code: `CHP modeling.py` (and a backup copy).
- Report: `Design and Analysis of a Combined Heat and Power.pdf`.
- Language: Python 3.10+

## Features
- Computes state properties using **CoolProp**
- Iterative optimization of extraction fraction to meet **power** and **heat** demand
- Scenarios for **normal** and **cold-day** operation
- Daily demand profile generator and plotting utilities

## Quick start
```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run
python "CHP modeling.py"
```

> Note: The script uses `CoolProp`. If you see import/runtime errors, ensure the build tools for your platform are available or install prebuilt wheels.

## Project structure
```
.
├── CHP modeling.py
├── CHP modeling - Copy.py
├── Design and Analysis of a Combined Heat and Power.pdf
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Inputs & assumptions
Key pressures, temperatures, efficiencies, and demand targets are defined in the `CHPSystem.__init__` configuration block.

## License
MIT — see `LICENSE`.
