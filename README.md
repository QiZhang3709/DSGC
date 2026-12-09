# DSGC: A Diffusion-Guided and Structure-Regularized Graph Condensation Method

This standalone example supports three workflows: train DSGC from scratch, train new graph convolutional networks (GCNs) on a saved condensed graph, or reproduce the archived test accuracies with the saved GCN weights.

The raw Planetoid files for all three datasets are in `data/`. Each of the nine dataset and reduction-rate combinations has an entry in `presets.json` and a file in `checkpoints/`. Each checkpoint contains the synthetic node features, adjacency matrix, class labels, and weights of downstream GCNs.

## Quick start

Run the commands below from this directory in your DSGC environment.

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

