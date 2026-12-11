# Run python -m src.importance_matrix.run_imatrix_sweep --full --plan
"""Run the imatrix recovery sweep; use --plan to inspect without launching models."""
from src.importance_matrix.imatrix_sweep import main

if __name__ == '__main__':
    main()
