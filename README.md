# DSGC: A Diffusion-Guided and Structure-Regularized Graph Condensation Method

This standalone example supports three workflows: train DSGC from scratch, train new graph convolutional networks (GCNs) on a saved condensed graph, or reproduce the archived test accuracies with the saved GCN weights.

The raw Planetoid files for all three datasets are in `data/`. PyTorch Geometric (PyG) builds its local cache on the first run. Each of the nine dataset and reduction-rate combinations has an entry in `presets.json` and a file in `checkpoints/`. Each checkpoint contains the synthetic node features, adjacency matrix, class labels, and weights of three downstream GCNs.

## Quick start

Run the commands below from this directory in your DSGC environment. The example uses Python, NumPy, SciPy, PyTorch 2.6 or later, and PyG. Training DSGC from scratch also requires `torch-sparse` and `torch-scatter` builds compatible with your PyTorch installation and, if applicable, your CUDA version. The archived training runs used PyTorch 2.11.0 and PyG 2.7.0. The example was verified on CPU with PyTorch 2.10.0 and PyG 2.7.0.

```bash
# 1. Reproduce the archived scores by running the three saved GCNs on the original test nodes.
python run.py replay --dataset cora --rate 0.5 --device cpu

# 2. Train and evaluate three new GCNs on the same saved condensed graph.
python run.py evaluate --dataset cora --rate 0.5 --device cuda:0

# 3. Condense the graph from scratch with the selected weights, evaluate it, and save the graph and GCNs.
python run.py train --dataset cora --rate 0.5 --device cuda:0

# 4. Reproduce the scores from the checkpoint created in step 3.
python run.py replay --dataset cora --rate 0.5 --checkpoint runs/cora_0.5_seed3407.pt
```

- `--dataset` accepts `cora`, `citeseer`, or `pubmed`.
- `--rate` is the number of synthetic nodes divided by the number of original **training nodes**. It accepts `0.25`, `0.5` (default), or `1`. The paper reports the percentage of **all nodes** retained. For example, on Cora, `--rate 0.5` gives 70 synthetic nodes, or about 2.6% of the full graph.
- `--device` accepts `cpu` or a GPU such as `cuda:0`. All three commands use CUDA by default when available.
- `--data-root /path/to/data` lets you reuse an existing Planetoid data directory.

