import torch
import torch.nn as nn
from layers.gcn import GCN
from layers.gat import GAT  # 你刚写的多头 GAT 层（记得放到 model_node/layers.py）


class GraphEncoder(nn.Module):
    def __init__(self, n_in, n_h, num_layers, dropout, encoder_type="gat", concat=True):
        super(GraphEncoder, self).__init__()
        self.encoder_type = encoder_type.lower()
        self.num_layers = num_layers
        self.dropout = nn.Dropout(p=dropout)
        self.act = nn.ReLU()

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for i in range(num_layers):
            if self.encoder_type == "gcn":
                in_dim = n_in if i == 0 else n_h
                out_dim = n_h
                conv = GCN(in_dim, out_dim)
            elif self.encoder_type == "gat":
                in_dim = n_in if i == 0 else (n_h if concat else n_h)
                out_dim = n_h
                conv = GAT(in_dim, out_dim)
            self.convs.append(conv)
            if self.encoder_type == "gat":
                out_dim_bn = out_dim
            else:
                out_dim_bn = out_dim
            self.bns.append(nn.BatchNorm1d(out_dim_bn))

    def forward(self, seq, adj, sparse=True, LP=False):
        graph_output = torch.squeeze(seq, dim=0)  # (N, F)
        xs = []
        for i in range(self.num_layers):
            input_data = (graph_output, adj)
            if i:
                graph_output = self.convs[i](input_data, sparse) + graph_output
            else:
                graph_output = self.convs[i](input_data, sparse)
            if LP:
                graph_output = self.bns[i](graph_output)
                graph_output = self.dropout(graph_output)

            xs.append(graph_output)
        return graph_output.unsqueeze(dim=0)
