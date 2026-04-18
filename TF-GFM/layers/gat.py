import torch
import torch.nn as nn
import torch.nn.functional as F

class GAT(nn.Module):
    def __init__(self, in_ft, out_ft, act=None, bias=True, negative_slope=0.2):
        """
        单头 GAT 层
        Args:
            in_ft: 输入维度
            out_ft: 输出维度
            bias: 是否带偏置
            negative_slope: LeakyReLU 负斜率
        """
        super(GAT, self).__init__()
        self.fc = nn.Linear(in_ft, out_ft, bias=False)
        self.attn_src = nn.Parameter(torch.FloatTensor(out_ft, 1))
        self.attn_dst = nn.Parameter(torch.FloatTensor(out_ft, 1))
        self.leakyrelu = nn.LeakyReLU(negative_slope)
        self.act = nn.PReLU()

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_ft))
            self.bias.data.fill_(0.0)
        else:
            self.register_parameter('bias', None)

        # 参数初始化
        self.weights_init(self.fc)
        nn.init.xavier_uniform_(self.attn_src.data)
        nn.init.xavier_uniform_(self.attn_dst.data)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, input, sparse=True):
        seq = input[0].cuda()
        adj = input[1].cuda()

        # 线性变换
        h = self.fc(seq)

        # 注意力分数
        a_i = (h @ self.attn_src).squeeze(-1)
        a_j = (h @ self.attn_dst).squeeze(-1)

        if sparse:
            adj = adj.coalesce()
            idx = adj.indices()
            rows, cols = idx[0], idx[1]

            e = self.leakyrelu(a_i[rows] + a_j[cols])
            exp_e = torch.exp(e)
            denom = torch.zeros(h.size(0), device=h.device)
            denom.index_add_(0, rows, exp_e)
            alpha = exp_e / (denom[rows] + 1e-12)

            attn_adj = torch.sparse_coo_tensor(idx, alpha, size=adj.size(), device=h.device)
            out = torch.sparse.mm(attn_adj, h)
        else:
            if adj.dim() == 3:
                adj = adj.squeeze(0)
            e = self.leakyrelu(a_i.unsqueeze(1) + a_j.unsqueeze(0))
            mask = adj != 0
            e_masked = e.masked_fill(~mask, -9e15)
            alpha = F.softmax(e_masked, dim=1) * mask.float()
            out = torch.mm(alpha, h)

        if self.bias is not None:
            out = out + self.bias
        return self.act(out)
