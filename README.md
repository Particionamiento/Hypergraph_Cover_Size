# Covered and Size-Constrained Hypergraph Partitioning

This repository contains the implementation and computational experiments associated with the paper **"Optimising Hypergraph Partitioning"**, by Karen Acosta, Andrés Miniguano-Trujillo, Diego Recalde, and Ramiro Torres.

The paper has been submitted to a journal.

## Overview

In this work, we address the problem of partitioning a weighted hypergraph into a prescribed number of components according to an optimisation criterion.

Two variants of the hypergraph partitioning problem are considered:

1. **Size-constrained partitioning:** The partition must satisfy predefined size constraints.
2. **Cover-based partitioning:** The subsets forming the partition must constitute a cover of the hypergraph.

Both problems are formulated using a rational objective function based on a cumulative sum of Rayleigh quotients. These quotients involve an appropriate hypergraph Laplacian and the degree matrix of the hypergraph.

The objective promotes dense connections within clusters and sparse interactions between different clusters.

## Methodology

The proposed approaches include:

- Nonlinear integer programming formulations for the considered partitioning problems.
- A column generation heuristic assisted by spectral clustering.
- Computational experiments on simulated instances to evaluate the proposed methods.

The computational results are analysed and discussed in the associated paper.

## Repository Structure

The repository contains the following main components:

| Directory / File | Description |
|---|---|
| `Instancias/` | Input files used to construct the weighted hypergraph instances. |
| `Logs/` | Logs and records from previous computational experiments. |
| `Solucion/` | Information and results from previous experiments. |
| `Multiple/` | A reorganised version of the code designed to run multiple experiments. |
| `Modulo.py` | Python module containing the functions required to implement and execute the proposed methods. |
| `k-PartH_D.ipynb` | Jupyter notebook for the size-constrained partitioning problem, focusing on density. |
| `k-PartH_C.ipynb` | Jupyter notebook for the cover-based partitioning problem. |
| `requirements.txt` | File listing the Python dependencies required to run the code. |
| `Resultados_finales.xlsx` | Excel file containing the solutions obtained for the computational instances. |

The `Logs/`, `Solucion/`, and `Multiple/` directories are provided for reference and are not required to run the main experiments.

## Requirements

The implementation uses the following tools:

- Python
- Gurobi Optimizer
- Jupyter Notebook

A valid Gurobi license is required to execute the optimisation models.

The Python dependencies can be installed using the following command:

```bash
pip install -r requirements.txt
```

## Usage

The repository includes two Jupyter notebooks, one for each variant of the hypergraph partitioning problem.

Both notebooks provide the computational workflow required to obtain a \(k\)-partition and execute the different methods proposed in the paper.

### Size-Constrained Partitioning

Run the notebook `k-PartH_D.ipynb` to execute the methods associated with the size-constrained partitioning problem, focusing on density.

### Cover-Based Partitioning

Run the notebook `k-PartH_C.ipynb` to execute the methods associated with the cover-based partitioning problem.

### Running the Experiments

To reproduce the experiments:

1. Clone or download this repository.
2. Install the required Python dependencies using `requirements.txt`.
3. Ensure that Gurobi is properly installed and configured with a valid license.
4. Open the corresponding Jupyter notebook (`k-PartH_D.ipynb` or `k-PartH_C.ipynb`).
5. Select the input instance you want to run from the available instances in the `Instancias/` directory.
6. Execute the notebook cells to run the methods and obtain the computational results.

The input instances required to construct the weighted hypergraphs are available in the `Instancias/` directory.

## Computational Results

The repository includes the solutions obtained for the computational instances in the file `Resultados_finales.xlsx`.

The experiments evaluate the proposed formulations and heuristic approaches on simulated instances. Further details and the analysis of the computational results are provided in the paper.

## Citation

If you use this repository in your research, please cite the associated paper.

The BibTeX entry will be updated once the publication information is available.

```bibtex
@article{acosta_hypergraph_partitioning,
  title   = {Optimising Hypergraph Partitioning},
  author  = {Acosta, Karen and Miniguano-Trujillo, Andrés
             and Recalde, Diego and Torres, Ramiro},
  note    = {Submitted to a journal}
}
```

## License

The license for this repository has not yet been specified.

## Contact

For questions regarding the implementation or the computational experiments, please contact the authors.
