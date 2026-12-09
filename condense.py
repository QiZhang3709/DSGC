from collections import Counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.loader import NeighborSampler
from torch_sparse import SparseTensor

from evaluate import GCN, normalize_dense
from regularizers import StructureRegularizers


class EdgePredictor(nn.Module):
    def __init__(self, features, nodes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2 * features, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 1),
        )
        # The archived predictor resets all layers once after construction.
        for layer in self.network:
            if isinstance(layer, (nn.Linear, nn.BatchNorm1d)):
                layer.reset_parameters()
        indices = torch.arange(nodes)
        self.register_buffer("row", indices.repeat_interleave(nodes))
        self.register_buffer("col", indices.repeat(nodes))

    def forward(self, x):
        pairs = torch.cat((x[self.row], x[self.col]), dim=1)
        logits = self.network(pairs).reshape(len(x), len(x))
        adj = ((logits + logits.T) / 2).sigmoid()
        return adj - adj.diagonal().diag()


def synthetic_classes(train_y, rate):
    counts = sorted(Counter(train_y.tolist()).items(), key=lambda item: item[1])
    budget = int(len(train_y) * rate)
    labels, slices = [], {}
    for i, (label, count) in enumerate(counts):
        size = budget - len(labels) if i == len(counts) - 1 else max(1, int(count * rate))
        slices[label] = slice(len(labels), len(labels) + size)
        labels.extend([label] * size)
    return torch.tensor(labels), slices


def condense(data, rate, weights, epochs, device, evaluate):
    """Run native DosCond rounds 0 through epochs, with DSGC's three structural losses."""
    x, y = data.x.to(device), data.y.to(device)
    train_y = data.y[data.train]
    labels, slices = synthetic_classes(train_y, rate)
    labels = labels.to(device)
    predictor = EdgePredictor(x.size(1), len(labels)).to(device)
    # Preserve the CPU RNG draw used before DosCond replaces this tensor with real features.
    features = nn.Parameter(torch.randn(len(labels), x.size(1)).to(device))
    class_nodes = [data.train[train_y == c].numpy() for c in range(data.nclass)]
    sizes = [slices[c].stop - slices[c].start for c in range(data.nclass)]
    initial = np.concatenate([np.random.permutation(nodes)[:size] for nodes, size in zip(class_nodes, sizes)])
    with torch.no_grad():
        features.copy_(x[initial])

    structure_loss = StructureRegularizers(data, features, labels, weights)
    feature_optimizer = torch.optim.Adam([features], lr=0.001)
    edge_optimizer = torch.optim.Adam(predictor.parameters(), lr=0.001)
    adjacency = SparseTensor.from_torch_sparse_coo_tensor(data.normalized_adj).t()
    sampler = NeighborSampler(adjacency, sizes=[10, 5], return_e_id=False)

    def snapshot():
        with torch.no_grad():
            return {"x": features.detach().clone(), "adj": predictor(features).detach(), "y": labels}

    for epoch in range(epochs + 1):
        model = GCN(x.size(1), data.nclass, dropout=0.).to(device)
        model.reset_parameters()
        parameters = tuple(model.parameters())
        adj = predictor(features)
        adj_norm = normalize_dense(adj)
        loss = x.new_zeros(())

        for label, nodes in enumerate(class_nodes):
            batch_size, node_ids, blocks = sampler.sample(np.random.permutation(nodes)[:256])
            hidden = model.layers[0](x[node_ids], blocks[0].adj_t.to(device)).relu()
            output = model.layers[1](hidden, blocks[1].adj_t.to(device)).log_softmax(dim=1)
            real_loss = F.nll_loss(output, y[node_ids[:batch_size]])
            real_grad = torch.autograd.grad(real_loss, parameters)

            subset = slices[label]
            synthetic_loss = F.nll_loss(model(features, adj_norm)[subset], labels[subset])
            synthetic_grad = torch.autograd.grad(synthetic_loss, parameters, create_graph=True)
            real = torch.cat([g.flatten() for g in real_grad])
            synthetic = torch.cat([g.flatten() for g in synthetic_grad])
            loss = loss + (sizes[label] / max(sizes)) * (synthetic - real).square().sum()

        feature_optimizer.zero_grad()
        edge_optimizer.zero_grad()
        (loss + structure_loss(features, adj)).backward()
        (edge_optimizer if epoch % 50 < 10 else feature_optimizer).step()

        # The three GCN fits consume RNG used by subsequent condensation rounds.
        if epoch < epochs and epoch in (400, 600, 800, 1000, 1200, 1600, 2000, 3000, 4000, 5000):
            print(f"Condensation round {epoch}/{epochs}", flush=True)
            evaluate(snapshot())

    return snapshot()
