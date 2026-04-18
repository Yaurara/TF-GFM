import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter


class prefeatureprompt(nn.Module):
    def __init__(self, texttokens, dim, type: str, head_num=8):
        super(prefeatureprompt, self).__init__()
        # self.precomposedfeature = composedtoken(texttokens, type)
        self.preopenfeature = downstreamprompt(dim)
        # self.combineprompt = combineprompt()

    def forward(self, seq):
        # seq1 = self.precomposedfeature(seq)
        seq2 = self.preopenfeature(seq)
        # ret = self.combineprompt(seq1, seq2)
        return seq2

    def return_weight(self):
        return self.precomposedfeature.return_weight()



class composedtoken(nn.Module):
    def __init__(self, texttokens, type: str):

        super(composedtoken, self).__init__()
        self.texttokens = texttokens
        self.prompt = weighted_prompt(len(texttokens)).cuda()
        self.type = type

    def forward(self, seq):
        texttoken = torch.cat(self.texttokens, dim=0)
        texttoken = self.prompt(texttoken)
        if self.type == 'add':
            texttoken = texttoken.repeat(seq.shape[0], 1)
            rets = texttoken + seq
        elif self.type == 'mul':
            rets = texttoken * seq
        else:
            raise ValueError(f"Unknown combine type: {self.type}")
        return rets

    def return_weight(self):
        return self.prompt.return_weight()

class downprompt(nn.Module):
    def __init__(self,  pretoken_weights, ft_in, nb_classes, type, feature_dim):
        super(downprompt, self).__init__()
        pre = [w for w in pretoken_weights]
        self.prefeature = prefeatureprompt(pre, dim=feature_dim, type=type, head_num=4)
        self.nb_classes = nb_classes
        self.ft_in = ft_in
        self.leakyrelu = nn.ELU()
        self.register_buffer("ave", torch.zeros(nb_classes, ft_in))


    def forward(self, edge_index, features,  adj, sparse, gcn, idx,labels=None, train=0):
        device = features.device
        if self.ave.device != device:
            self.ave = self.ave.to(device)
        # features1 = self.prefeature(features)
        features1 = features
        embeds1 = gcn.embed(edge_index, features1).squeeze()
        pretrain_embs1 = embeds1[idx]
        rawret = pretrain_embs1
        if train == 1:
            ave_new = averageemb(labels=labels, rawret=rawret, nb_class=self.nb_classes).to(device)
            if ave_new.shape == self.ave.shape:
                self.ave.data.copy_(ave_new)
            else:
                self.ave = ave_new
        cat = torch.cat((rawret, self.ave), dim=0)
        sim = torch.cosine_similarity(cat.unsqueeze(1), cat.unsqueeze(0), dim=-1)

        K = rawret.size(0)
        C = self.nb_classes
        logits = sim[:K, K:K + C]  # (K, C)

        ret = F.softmax(logits, dim=1)  # (K, C)
        return ret

    def return_weight(self):
        return self.prefeature.return_weight()

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)


class combineprompt(nn.Module):
    def __init__(self):
        super(combineprompt, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(1, 2), requires_grad=True)
        self.act = nn.ELU()
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, graph_embedding1, graph_embedding2):
        graph_embedding = self.weight[0][0] * graph_embedding1 + self.weight[0][1] * graph_embedding2
        return self.act(graph_embedding)


def averageemb(labels, rawret, nb_class):
    retlabel = torch_scatter.scatter(src=rawret, index=labels, dim=0, reduce='mean')
    return retlabel


class weighted_prompt(nn.Module):
    def __init__(self, weightednum):
        super(weighted_prompt, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(1, weightednum), requires_grad=True)
        self.act = nn.ELU()
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, graph_embedding):
        graph_embedding = torch.mm(self.weight, graph_embedding)
        return graph_embedding
    def return_weight(self):
        return self.weight


class weighted_feature(nn.Module):
    def __init__(self, weightednum):
        super(weighted_feature, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(1, weightednum), requires_grad=True)
        self.act = nn.ELU()
        self.reset_parameters()

    def reset_parameters(self):
        self.weight[0][0].data.fill_(0)
        self.weight[0][1].data.fill_(1)

    def forward(self, graph_embedding1, graph_embedding2):
        graph_embedding = self.weight[0][0] * graph_embedding1 + self.weight[0][1] * graph_embedding2
        return self.act(graph_embedding)


class downstreamprompt(nn.Module):
    def __init__(self, hid_units):
        super(downstreamprompt, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(1, hid_units), requires_grad=True)
        self.act = nn.ELU()
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, graph_embedding):
        graph_embedding = self.weight * graph_embedding
        return graph_embedding
