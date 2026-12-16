# Codebase for the Project of the Seminar: Scientific Writing HS2026 at the University of Basel
## Compare Python and C++ Parallelization on Tiled Matrix-Matrix-Multiplication
### Important files and how to run them:
- First create a python virtual environment inside the 'src' directory with: `python -m venv .venv`
- For the required Python packages run:
`pip install pyomp matplotlib pandas numpy`
- The shell scripts for the Python and C++ experiments can be run as is, inside their directories. The C++ shell scripts compile and run the code directly.
- Python test files (test_*) test the runtime functions and the correctness of the matrix multiplication can be run as is e.g. `python test_pyomp.py`
- To create the plots and tables run the according Python files (starting with plot_* and table_*) as the comments instruct at the beginning of the respective Python scripts.
- - To evaluate the benchmark files run the 'plot_benchmark.py' scirpts given in the respective directory as follows: `python plot_benchmarks.py <benchmark_result_dir>`
- - To create the plots for specific block sizes to compare C++ and Python run 'plot_scaling.py' as for example for a block size of 32: `python plot_scaling.py python/resultsPyOmp main/resultsCppOpenmp --block 32`
- - To create the comparison plots for the sequential baselines run plot_compare_blocksize.py with `python plot_compare_blocksize.py python/resultsPythonSeq main/resultsCppSeq --labels Python C++`
- - To crete the tables that reflect the data from the plots created through plot_scaling.py run table_mean_e2e.py as follows: `python table_mean_e2e.py python/resultsPyOmp --csv table.csv` and `python table_mean_e2e.py main/resultsCppOpenmp --csv table.csv`