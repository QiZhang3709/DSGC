"""Two-layer GCN shared by condensation and downstream evaluation."""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def normalize_dense(adj):
    with_loops = adj + torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype)
    scale = torch.diag(with_loops.sum(1).pow(-0.5))
    return scale @ with_loops @ scale


class GraphConvolution(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.empty(out_dim))
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1 / math.sqrt(self.weight.size(0))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x, adj):
        support = x @ self.weight
        if isinstance(adj, torch.Tensor):
            return torch.spmm(adj, support) + self.bias
        return adj.matmul(support) + self.bias  # PyG sampled SparseTensor


class GCN(nn.Module):
    def __init__(self, in_dim, num_classes, dropout=0.5):
        super().__init__()
        self.layers = nn.ModuleList([GraphConvolution(in_dim, 256), GraphConvolution(256, num_classes)])
        self.dropout = dropout

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

    def forward(self, x, adj):
        x = F.relu(self.layers[0](x, adj))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return F.log_softmax(self.layers[1](x, adj), dim=1)


class Evaluator:
    def __init__(self, data, device):
        self.device = device
        self.x, self.y = data.x.to(device), data.y.to(device)
        self.adj = data.normalized_adj.to(device)
        self.val, self.test = data.val.to(device), data.test.to(device)
        self.num_classes = data.nclass

    def _model(self):
        return GCN(self.x.size(1), self.num_classes).to(self.device)

    @torch.no_grad()
    def _correct(self, model, indices):
        model.eval()
        scores = model(self.x, self.adj)[indices]
        return int((scores.argmax(1) == self.y[indices]).sum().item())

    @torch.no_grad()
    def score(self, state):
        """Run a saved validation-selected GCN on the original test nodes."""
        model = self._model()
        model.load_state_dict(state)
        return self._correct(model, self.test) / len(self.test)

    def fit(self, graph, steps=600):
        """Fit a fresh GCN on the condensed graph; select its earliest best validation step."""
        model = self._model()
        model.reset_parameters()  # Native evaluation reinitializes once on the target device.
        x = graph['x'].detach().to(self.device)
        y = graph['y'].to(self.device)
        adj = normalize_dense(graph['adj'].detach().to(self.device))
        best_correct = -1
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        for step in range(steps):
            if step == steps // 2:
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
            model.train()
            optimizer.zero_grad()
            F.nll_loss(model(x, adj), y).backward()
            optimizer.step()
            correct = self._correct(model, self.val)
            if correct > best_correct:
                best_correct = correct
                best_state = deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        accuracy = self._correct(model, self.test) / len(self.test)
        return accuracy, {name: value.cpu() for name, value in best_state.items()}
