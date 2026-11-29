> 📊 **free trading signals — daily picks** · [daily picks](https://194-242-56-10.sslip.io/m/gh)

# Factor Base

This is a Python project for quantitative factor research and backtesting. It mainly covers workflows such as factor generation, preprocessing, correlation analysis, factor selection, and backtesting.

## Directory Overview

- `factor_mining/`: Code related to factor mining and the knowledge base
- `backtest_factor/`: Helper code related to factor backtesting
- `corr_checker/`: Tool for checking factor correlation
- `code_genertor/`: Helper modules related to code generation
- `optimizer/`: Optimization-related code
- Scripts in the root directory: Provide entry points for batch factor processing, correlation analysis, factor selection, and backtesting

## Main Features

- Factor mining and knowledge base construction
- Factor preprocessing and feature generation
- Factor correlation/IC analysis
- Various backtesting scripts and experiment entry points

## Environment Requirements

Python 3.10+ is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
python batch_factor_processor.py
```

You can also run other scripts as needed, for example:

```bash
python factor_correlation_analysis.py
python factor_selection_recommendation.py
```

## Notes

To make it easier to upload to GitHub while keeping the core code, this repository has added a large number of generated results, logs, and intermediate artifacts to the ignore rules, so experimental outputs are not committed.

If you want to push this project to GitHub, you can run:

```bash
git init
git branch -M main
git remote add origin <your-github-repo-url>
git add .
git commit -m "Initial commit"
git push -u origin main
```

---

**📡 free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
