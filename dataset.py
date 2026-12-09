from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures


NAMES = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}


def load_data(name, root):
    with torch.serialization.safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]):
        graph = Planetoid(str(root), NAMES[name], split="public", transform=NormalizeFeatures())[0]
    row, col = graph.edge_index.numpy()
    n = graph.num_nodes
    adj = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    # Use the archived sparse GCN normalization; keep the loop-free graph for the regularizers.
    with_loops = adj + sp.eye(n, format="csr")
    inv = sp.diags(np.asarray(with_loops.sum(axis=1)).ravel() ** -0.5)
    norm = (inv @ with_loops @ inv).tocoo()
    indices = torch.from_numpy(np.stack((norm.row, norm.col)).astype(np.int64))
    normalized = torch.sparse_coo_tensor(indices, torch.from_numpy(norm.data).float(), (n, n)).coalesce()
    return SimpleNamespace(x=graph.x, y=graph.y, nclass=int(graph.y.max()) + 1,
                           train=graph.train_mask.nonzero().flatten(), val=graph.val_mask.nonzero().flatten(),
                           test=graph.test_mask.nonzero().flatten(), adj_full=adj, normalized_adj=normalized)
