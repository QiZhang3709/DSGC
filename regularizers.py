import math

import numpy as np
import torch


def original_transition(adjacency, like):
    edges = adjacency.tocsr(copy=True)
    edges.sum_duplicates()
    edges.setdiag(0)
    edges.eliminate_zeros()
    row, col = edges.nonzero()
    degree = np.diff(edges.indptr)
    isolated = np.flatnonzero(degree == 0)
    indices = np.stack((np.r_[row, isolated], np.r_[col, isolated]))
    values = np.r_[1.0 / degree[row], np.ones(len(isolated))]
    return torch.sparse_coo_tensor(torch.as_tensor(indices, device=like.device),
                                   like.new_tensor(values), edges.shape).coalesce()


def responses(probes, transition):
    once = transition @ probes
    energy = transition @ probes.square() - 2 * probes * once + probes.square()
    flux = probes - once
    return energy, flux, -once, transition @ once


class StructureRegularizers:
    @torch.no_grad()
    def __init__(self, data, initial_x, labels, weights):
        x = data.x.to(initial_x.device)
        generator = torch.Generator(device="cpu").manual_seed(3407)
        self.projection = torch.randn(x.size(1), 32, dtype=x.dtype, generator=generator).to(x.device)
        self.projection /= math.sqrt(32)

        anchors = torch.empty((len(labels), 3), dtype=torch.long, device=x.device)
        for label in labels.unique().tolist():
            candidates = data.train[data.y[data.train] == label].to(x.device)
            rows = torch.where(labels == label)[0]
            distances = torch.cdist(initial_x[rows], x[candidates]).square()
            nearest = np.argsort(distances.cpu().numpy(), axis=1, kind="stable")[:, :3]
            anchors[rows] = candidates[torch.as_tensor(nearest, device=x.device)]

        transition = original_transition(data.adj_full, x)
        self.targets = [r[anchors].mean(dim=1) for r in responses(x @ self.projection, transition)]
        self.scales = [target.square().mean().clamp_min(1e-8) for target in self.targets]
        self.weights = (weights["energy"], weights["flux"], weights["spectral"], weights["spectral"])

    def __call__(self, x, adjacency):
        edges = adjacency - adjacency.diagonal().diag()
        degree = edges.sum(dim=1)
        isolated = degree == 0
        transition = edges / degree.masked_fill(isolated, 1)[:, None] + isolated.to(x.dtype).diag()
        loss = x.new_zeros(())
        for weight, result, target, scale in zip(self.weights, responses(x @ self.projection, transition),
                                                  self.targets, self.scales):
            loss = loss + weight * ((result - target).square().mean() / scale)
        return loss
