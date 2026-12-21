import torch
import torch.nn as nn
import numpy as np
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax, from_networkx
import torch.nn.functional as F
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from ..utils.removal_curve import target_count

from .node_selector import NodeSelector


class GDN(MessagePassing):
    def __init__(self, in_feats, out_feats, leaky_relu_negative_slope: float = 0.2):
        super(GDN, self).__init__(aggr="add")
        self.fc = nn.Linear(in_feats, out_feats, bias=True)
        self.linear_t = nn.Linear(in_feats, out_feats, bias=False)
        self.linear_s = nn.Linear(in_feats, out_feats, bias=False)
        self.attn = nn.Linear(out_feats, 1, bias=False)
        self.activation = nn.LeakyReLU(negative_slope=leaky_relu_negative_slope)
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize attention projections.
        gain = nn.init.calculate_gain("leaky_relu", self.activation.negative_slope)
        nn.init.xavier_normal_(self.fc.weight, gain=gain)
        nn.init.xavier_normal_(self.linear_t.weight, gain=gain)
        nn.init.xavier_normal_(self.linear_s.weight, gain=gain)
        nn.init.xavier_normal_(self.attn.weight, gain=gain)

    def forward(self, x, edge_index):
        # Normalize over the outgoing edges of each sender.
        out = self.propagate(edge_index, x=x)
        out = self.fc(out)
        return out

    def message(self, x_i, x_j, edge_index_j, size_j):
        hidden_src = self.linear_s(x_j)
        hidden_dst = self.linear_t(x_i)
        e = self.attn(self.activation(hidden_dst + hidden_src))
        alpha = softmax(e, edge_index_j, num_nodes=size_j)
        return x_j * alpha


class GCN(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GCN, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        # 修正：使用与原始代码相同的初始化方法
        stdv = 1.0 / (self.weight.size(1) ** 0.5)
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output


class DCRS(nn.Module):
    def __init__(self, fuse, nfeat, nhid):
        super(DCRS, self).__init__()
        self.GDN1 = GDN(nfeat, nhid)
        self.GDN2 = GDN(nhid, nhid)
        self.GDN3 = GDN(nhid, nhid)
        self.GDN4 = GDN(nhid, 1)

        self.GCN1 = GCN(nfeat, nhid)
        self.GCN2 = GCN(nhid, nhid)
        self.GCN3 = GCN(nhid, nhid)
        self.GCN4 = GCN(nhid, 1)

        self.a = fuse

    def forward(self, data, role_adj):
        x, edge_index = data.x, data.edge_index

        # 修正：使用 torch.relu 而不是 F.relu，与原始代码保持一致
        DiffEmb = torch.relu(self.GDN1(x, edge_index))
        DiffEmb = torch.relu(self.GDN2(DiffEmb, edge_index))
        DiffEmb = torch.relu(self.GDN3(DiffEmb, edge_index))
        DiffScore = self.GDN4(DiffEmb, edge_index)

        RoleEmb = torch.relu(self.GCN1(x, role_adj))
        RoleEmb = torch.relu(self.GCN2(RoleEmb, role_adj))
        RoleEmb = torch.relu(self.GCN3(RoleEmb, role_adj))
        RoleScore = self.GCN4(RoleEmb, role_adj)

        DismanScore = torch.sigmoid(
            torch.add((1 - self.a) * DiffScore, self.a * RoleScore)
        )
        return DismanScore

    def loss(self, score, adj, gamma: float = 1, mean: bool = True):
        # 确保张量在正确的设备上
        if adj.device != score.device:
            adj = adj.to(score.device)

        adj = adj.coalesce()
        rows, cols = adj.indices()
        factors = torch.log1p(score[rows] * adj.values())
        tmp = torch.exp(-torch.zeros_like(score).index_add(0, cols, factors))
        loss1 = tmp.mean() if mean else tmp.sum()
        loss2 = score.mean() if mean else score.sum()
        return loss1 + gamma * loss2


def _scipy_normalize(adj):
    """Row-normalize sparse matrix"""
    rowsum = np.array(adj.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.0
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(adj)
    return mx


def _sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
    )
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)


class DCRSSelector(NodeSelector):
    def __init__(
        self,
        fuse=0.4,
        nfeat=32,
        nhid=32,
        gamma=1.0,
        knn=5,
        epochs=200,
        lr=0.001,
        weight_decay=1e-5,
        device=None,
        **kwargs,
    ):

        self.fuse = fuse
        self.nfeat = nfeat
        self.nhid = nhid
        self.gamma = gamma
        if knn < 1:
            raise ValueError("knn must be positive")
        self.knn = knn
        if epochs < 1:
            raise ValueError("epochs must be positive")
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = (
            device
            if device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = None

    def _create_role_adj(self, G, features):
        """Constructs the role graph adjacency matrix using cosine similarity."""
        num_nodes = G.number_of_nodes()

        # 使用余弦相似度，与原始实现保持一致
        dist = cosine_similarity(features.cpu().numpy())

        # Exclude self before selecting neighbors, even when features tie.
        np.fill_diagonal(dist, -np.inf)
        count = min(self.knn, num_nodes - 1)
        inds = np.argpartition(-dist, count, axis=1)[:, :count]

        rows, cols = [], []
        for i, neighbors in enumerate(inds):
            for neighbor in neighbors:
                if neighbor != i:  # 排除自连接
                    rows.append(i)
                    cols.append(neighbor)

        # 构建稀疏邻接矩阵
        adj = sp.coo_matrix(
            (np.ones(len(rows)), (rows, cols)),
            shape=(num_nodes, num_nodes),
            dtype=np.float32,
        )

        # 使其对称：adj = adj + adj.T - adj ∩ adj.T
        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

        # 添加自连接并标准化
        normalized_adj = _scipy_normalize(adj + sp.eye(adj.shape[0]))
        role_adj = _sparse_mx_to_torch_sparse_tensor(normalized_adj)
        return role_adj.to(self.device)

    def _get_degree_features(self, G):
        """生成基于度的one-hot特征，与原始论文方法一致."""
        num_nodes = G.number_of_nodes()
        degrees = [d for n, d in G.degree()]
        max_degree = max(degrees) if degrees else 0

        # 确保特征维度至少为 nfeat
        feat_dim = max(max_degree + 1, self.nfeat)

        # 创建 one-hot 度特征
        features = torch.zeros(num_nodes, feat_dim)
        features[torch.arange(num_nodes), torch.tensor(degrees)] = 1

        # 如果需要，截断到指定维度
        if feat_dim > self.nfeat:
            return features[:, : self.nfeat]
        return features

    def select(self, G, num_elements):
        """
        训练 DCRS 模型并选择节点

        Args:
            G: NetworkX 图
            num_elements: 要选择的节点数量

        Returns:
            selected_nodes: 选中的节点列表
        """

        if num_elements <= 0 or not G:
            return []
        num_elements = min(num_elements, len(G))
        if len(G) == 1:
            return list(G)

        # 1. 数据准备
        data = from_networkx(G)

        # Keep the signal propagated on edges separate from role similarity.
        if not hasattr(data, "x") or data.x is None:
            data.x = torch.ones(len(G), self.nfeat)

        data.x = data.x.float().to(self.device)
        data.edge_index = data.edge_index.to(self.device)

        # 为损失函数创建邻接矩阵
        adj_raw = nx.to_scipy_sparse_array(G, weight=None, format="coo")
        adj = _sparse_mx_to_torch_sparse_tensor(adj_raw + sp.eye(adj_raw.shape[0])).to(
            self.device
        )

        # 创建角色邻接矩阵
        degree = np.array([G.degree[v] for v in G], dtype=float)
        triangles = np.array(list(nx.triangles(G).values()))
        base = np.column_stack((degree, degree + triangles))
        sums = adj_raw @ base
        role_features = np.column_stack(
            (base, sums, sums / degree.clip(min=1)[:, None])
        )
        role_adj = self._create_role_adj(G, torch.tensor(role_features))

        # 2. 模型初始化
        self.model = DCRS(self.fuse, data.x.size(1), self.nhid).to(self.device)
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        self.model.train()

        best_count = len(G) + 1
        best_order = []
        patience_counter = 0
        nodes = list(G)
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            score = self.model(data, role_adj).flatten()
            loss = self.model.loss(score, adj, gamma=self.gamma, mean=False)
            order = [
                nodes[i]
                for i in score.detach().argsort(descending=True, stable=True).tolist()
            ]
            count = target_count(G, order)
            if count < best_count or (count == best_count and len(G) < 100):
                best_count = count
                best_order = order
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= 12 and epoch >= 99:
                break
            loss.backward()
            optimizer.step()
        self.model.eval()
        return best_order[:num_elements]
