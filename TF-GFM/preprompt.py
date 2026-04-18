import numpy as np
import torch.nn as nn
from torch.nn import ELU

from models import Lp
from layers import AvgReadout
from sklearn.decomposition import PCA


def pca_compression(seq, k):
    pca = PCA(n_components=k)
    seq = pca.fit_transform(seq)
    return seq


def svd_compression(seq, k):
    res = np.zeros_like(seq)
    U, Sigma, VT = np.linalg.svd(seq)
    print(U[:, :k].shape)
    print(VT[:k, :].shape)
    res = U[:, :k].dot(np.diag(Sigma[:k]))

    return res


class combineprompt(nn.Module):
    def __init__(self):
        super(combineprompt, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(1, 2), requires_grad=True)
        self.act = nn.ELU()
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

        self.weight[0][0].data.fill_(0)
        self.weight[0][1].data.fill_(1)

    def forward(self, graph_embedding1, graph_embedding2):
        graph_embedding = self.weight[0][0] * graph_embedding1 + self.weight[0][1] * graph_embedding2
        return self.act(graph_embedding)


import torch
from functools import partial
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import BatchNorm, GCNConv, LayerNorm


def sce_loss(x, y, alpha=1):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)

    loss = loss.mean()
    return loss


def mask(x, mask_rate=0.5):
    num_nodes = x.shape[0]
    perm = torch.randperm(num_nodes, device=x.device)
    num_mask_nodes = int(mask_rate * num_nodes)
    mask_nodes = perm[: num_mask_nodes]

    return mask_nodes


class MultiLayerGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=2, dropout=0.5, residual=True):
        super(MultiLayerGCN, self).__init__()
        self.num_layers = num_layers
        self.residual = residual
        self.dropout = dropout

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()


        self.layers.append(GCNConv(in_dim, hidden_dim))
        self.norms.append(LayerNorm(hidden_dim))
        for _ in range(num_layers - 1):
            self.layers.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(LayerNorm(hidden_dim))

        self.act = nn.ELU()

    def forward(self, x, edge_index):
        h = x
        for i in range(self.num_layers):
            h_in = h
            h = self.layers[i](h, edge_index)
            h = self.norms[i](h)
            h = self.act(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            if self.residual and h_in.shape == h.shape:
                h = h + h_in
        return h


class MG(nn.Module):
    def __init__(self, in_hidden, out_hidden, p, mask_rate=0.3):
        super(MG, self).__init__()
        self.encoder = MultiLayerGCN(in_hidden, out_hidden, num_layers=3, dropout=p)
        self.mask_rate = mask_rate
        self.proj = nn.Sequential(
            nn.Linear(out_hidden, out_hidden),
            nn.ELU(),
            nn.Linear(out_hidden, out_hidden)
        )

    def forward(self, edge_index, feat):

        mask_nodes1 = mask(feat, mask_rate=self.mask_rate)
        x1 = feat.clone()
        x1[mask_nodes1] = 0
        h1 = self.encoder(x1, edge_index)

        mask_nodes2 = mask(feat, mask_rate=self.mask_rate)
        x2 = feat.clone()
        x2[mask_nodes2] = 0
        h2 = self.encoder(x2, edge_index)

        z1, z2 = self.proj(h1), self.proj(h2)


        loss = self.info_nce_loss(z1, z2)
        return loss

    def info_nce_loss(self, z1, z2, tau=0.5):
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        sim = torch.mm(z1, z2.t()) / tau
        labels = torch.arange(z1.size(0)).to(z1.device)
        return F.cross_entropy(sim, labels)

    def get_embed(self, edge_index, feat):
        return self.encoder(feat, edge_index)




class PrePrompt(nn.Module):
    def __init__(self, n_in, n_h, type, num_sources=4, mask_rate=0.2, drop_out=0.5):
        super(PrePrompt, self).__init__()
        self.lp = Lp(n_in, n_h)
        self.gcn = MG(n_in, n_h, drop_out, mask_rate).to('cuda')
        self.read = AvgReadout()
        self.sigm = nn.ELU()
        self.pre_texts = nn.ModuleList(
            [textprompt(n_in, type) for _ in range(num_sources)]
        )

        self.loss = nn.BCEWithLogitsLoss()

    def forward(self, edge_indexs, seq_list):
        seq_list = [torch.squeeze(seq, 0) for seq in seq_list]
        pre_seqs = []
        for idx, pre_text in enumerate(self.pre_texts):

            pre_seqs.append(seq_list[idx])
        lp_loss = 0
        for idx, pre_text in enumerate(pre_seqs):
            lp_loss += self.gcn(edge_indexs[idx], pre_text)

        lp_loss.requires_grad_(True)
        return lp_loss

    def embed(self, edge_index, feat):
        return self.gcn.get_embed(edge_index, feat)


class textprompt(nn.Module):
    def __init__(self, hid_units, type):
        super(textprompt, self).__init__()
        self.act = nn.ELU()
        self.weight = nn.Parameter(torch.FloatTensor(1, hid_units), requires_grad=True)
        self.prompttype = type
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, graph_embedding):
        if self.prompttype == 'add':
            weight = self.weight.repeat(graph_embedding.shape[0], 1)
            graph_embedding = weight + graph_embedding
        if self.prompttype == 'mul':
            graph_embedding = self.weight * graph_embedding

        return graph_embedding


def mygather(feature, index):
    input_size = index.size(0)
    index = index.flatten()
    index = index.reshape(len(index), 1)
    index = torch.broadcast_to(index, (len(index), feature.size(1)))
    res = torch.gather(feature, dim=0, index=index)
    return res.reshape(input_size, -1, feature.size(1))


def compare_loss(feature, tuples, temperature):
    h_tuples = mygather(feature, tuples)
    temp = torch.arange(0, len(tuples))
    temp = temp.reshape(-1, 1)
    temp = torch.broadcast_to(temp, (temp.size(0), tuples.size(1)))
    temp = temp.cuda()
    h_i = mygather(feature, temp)
    sim = F.cosine_similarity(h_i, h_tuples, dim=2)
    exp = torch.exp(sim)
    exp = exp / temperature
    exp = exp.permute(1, 0)
    numerator = exp[0].reshape(-1, 1)
    denominator = exp[1:exp.size(0)]
    denominator = denominator.permute(1, 0)
    denominator = denominator.sum(dim=1, keepdim=True)
    res = -1 * torch.log(numerator / denominator)
    return res.mean()
