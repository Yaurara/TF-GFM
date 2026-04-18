import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="outdated")

from torch_geometric.datasets import (
    TUDataset, FB15k_237, NELL, Planetoid, WikiCS,
    Amazon, MoleculeNet, Flickr, Actor, WebKB, Reddit, Coauthor, Twitch
)
from ogb.nodeproppred import PygNodePropPredDataset
from dataset import WN18RRDataset
from dataset import OurFacebookPageDataset


def load_data(name, root="../dataset/"):
    if name in ["Cora", "CiteSeer", "PubMed"]:
        return Planetoid(root, name)
    elif name == "WikiCS":
        return WikiCS(os.path.join(root, "WikiCS"))
    elif name == "Photo":
        return Amazon(root, "Photo")
    elif name == "Computers":
        return Amazon(root, "Computers")
    elif name == "CS" or name == "Physics":
        return Coauthor(root, name)
    elif name == "EN":
        return Twitch(root, name)
    elif name == "ogbn_arxiv":
        return PygNodePropPredDataset(name="ogbn-arxiv", root=root)
    elif name == "Flickr":
        return Flickr(root+"/Flickr")
    elif name == "Actor":
        return Actor(root+"/Actor")
    elif name in ["cornell"]:
        return WebKB(root, name.capitalize())
    elif name == "Reddit":
        return Reddit(os.path.join(root, "Reddit"))
    # === 图分类类 ===
    elif name in ["NCI1", "PROTEINS", "ENZYMES", "DD"]:
        return TUDataset(root, name)
    elif name in ["hiv", "bbbp", "muv","BACE"]:
        return MoleculeNet(root, name)

    # === 知识图谱类 ===
    elif name == "FB15K-237":
        return FB15k_237(os.path.join(root, "FB15k_237"))
    elif name == "NELL":
        return NELL(os.path.join(root, "NELL"))
    elif name == "WN18RR":
        return WN18RRDataset(os.path.join(root, "WN18RR"))

    elif name == "FacebookPage":
        return OurFacebookPageDataset(os.path.join(root, "FacebookPage"), name="musae_facebook")

    else:
        raise ValueError(f"未知的数据集: {name}")
import os
import torch
from scipy.io import loadmat
from torch_geometric.data import Data


def load_mat_data(dataset_name, root_dir="../pca_data"):
    mat_path = os.path.join(root_dir, f"{dataset_name}.mat")
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"未找到文件: {mat_path}")
    mat_data = loadmat(mat_path)
    features = torch.tensor(mat_data['features'], dtype=torch.float)
    edge_index = torch.tensor(mat_data['edge_index'], dtype=torch.long)
    labels = torch.tensor(mat_data['labels'], dtype=torch.float)
    labels = labels.view(-1)
    if 'slices_x' not in mat_data and 'slices' in mat_data:
        data = Data(
            x=features,
            edge_index=edge_index,
            y=labels
        )
        return data
    slices = {}
    if 'slices_x' in mat_data:
        slices['x'] = torch.tensor(mat_data['slices_x'].flatten(), dtype=torch.long)
    if 'slices_edge_index' in mat_data:
        slices['edge_index'] = torch.tensor(mat_data['slices_edge_index'].flatten(), dtype=torch.long)
    if 'slices_y' in mat_data:
        slices['y'] = torch.tensor(mat_data['slices_y'].flatten(), dtype=torch.long)

    data = Data(
        x=features,
        edge_index=edge_index,
        y=labels,
        slices=slices
    )

    return data
