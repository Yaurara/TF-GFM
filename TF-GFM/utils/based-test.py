# bench_gnn.py
import argparse, os, random, csv, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.optim import Adam

from torch_geometric.nn import GCNConv, SAGEConv, GATConv, GINConv


# -----------------------------
# Utils
# -----------------------------
def seed_all(seed: int):
    random.seed(seed);
    np.random.seed(seed)
    torch.manual_seed(seed);
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def as_list(x):
    if isinstance(x, str):
        return [t.strip() for t in x.split(",") if t.strip()]
    return list(x)


@torch.no_grad()
def accuracy(logits, y):
    pred = logits.argmax(dim=-1)
    return (pred == y).float().mean().item()


class GCNNet(nn.Module):
    def __init__(self, in_dim, hid, out_dim, layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.layers.append(GCNConv(in_dim, hid, cached=True, normalize=True))
        for _ in range(layers - 2):
            self.layers.append(GCNConv(hid, hid, cached=True, normalize=True))
        self.layers.append(GCNConv(hid, out_dim, cached=True, normalize=True))

    def forward(self, x, edge_index):
        for conv in self.layers[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.layers[-1](x, edge_index)
        return x


class SAGENet(nn.Module):
    def __init__(self, in_dim, hid, out_dim, layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.layers.append(SAGEConv(in_dim, hid))
        for _ in range(layers - 2):
            self.layers.append(SAGEConv(hid, hid))
        self.layers.append(SAGEConv(hid, out_dim))

    def forward(self, x, edge_index):
        for conv in self.layers[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.layers[-1](x, edge_index)
        return x


class GATNet(nn.Module):
    def __init__(self, in_dim, hid, out_dim, layers=2, dropout=0.6, heads=8):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.layers.append(GATConv(in_dim, hid, heads=heads, dropout=dropout))
        for _ in range(layers - 2):
            self.layers.append(GATConv(hid * heads, hid, heads=heads, dropout=dropout))
        self.layers.append(
            GATConv(hid * heads if layers > 1 else in_dim, out_dim, heads=1, concat=False, dropout=dropout))

    def forward(self, x, edge_index):
        for conv in self.layers[:-1]:
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.layers[-1](x, edge_index)
        return x


class GINNet(nn.Module):
    def __init__(self, in_dim, hid, out_dim, layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()

        def mlp(in_c, out_c):
            return nn.Sequential(
                nn.Linear(in_c, hid),
                nn.ReLU(),
                nn.Linear(hid, out_c),
            )

        self.layers.append(GINConv(mlp(in_dim, hid)))
        for _ in range(layers - 2):
            self.layers.append(GINConv(mlp(hid, hid)))
        self.layers.append(GINConv(mlp(hid, hid)))
        self.classifier = nn.Linear(hid, out_dim)

    def forward(self, x, edge_index):
        for conv in self.layers:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


BUILDERS = {
    "GCN": GCNNet,
    "SAGE": SAGENet,
    "GAT": GATNet,
    "GIN": GINNet,
}

from torch_geometric.datasets import Planetoid, Amazon, Reddit, Coauthor
from torch_geometric.transforms import NormalizeFeatures, RandomNodeSplit
from torch_geometric.data import Data


def load_dataset(name: str, respect_planetoid_split=True, val_ratio=0.2, test_ratio=0.7) -> Data:
    name_low = name.lower()

    # Planetoid 系列
    if name in ["Cora", "Citeseer", "Pubmed"]:
        ds = Planetoid(root="data", name=name, transform=NormalizeFeatures())
        data = ds[0]
        if respect_planetoid_split and data.train_mask is not None:
            return data
        else:
            splitter = RandomNodeSplit(num_val=val_ratio, num_test=test_ratio)
            return splitter(data)

    # Amazon 系列
    elif name in ["Photo", "Computers"]:
        ds = Amazon(root="data", name=name, transform=NormalizeFeatures())
        data = ds[0]
        splitter = RandomNodeSplit(num_val=val_ratio, num_test=test_ratio)
        return splitter(data)

    # Reddit
    elif name in ["Reddit", "reddit"]:
        ds = Reddit(root="data/Reddit", transform=NormalizeFeatures())
        data = ds[0]
        splitter = RandomNodeSplit(num_val=val_ratio, num_test=test_ratio)
        return splitter(data)

    # Coauthor CS
    elif name_low in ["coauthorcs", "cs", "coauthor-cs"]:
        ds = Coauthor(root="data/CoauthorCS", name="CS", transform=NormalizeFeatures())
        data = ds[0]
        splitter = RandomNodeSplit(num_val=val_ratio, num_test=test_ratio)
        return splitter(data)

    # Coauthor Physics
    elif name_low in ["coauthorphysics", "physics", "coauthor-physics"]:
        ds = Coauthor(root="data/CoauthorPhysics", name="Physics", transform=NormalizeFeatures())
        data = ds[0]
        splitter = RandomNodeSplit(num_val=val_ratio, num_test=test_ratio)
        return splitter(data)

    else:
        raise ValueError(f"Unsupported dataset: {name}")


# -----------------------------
# Train / Eval with early stopping
# -----------------------------
def train_fullbatch(model, data, epochs, patience, lr, weight_decay, device):
    model = model.to(device)
    data = data.to(device)
    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state, best_val, bad = None, -1.0, 0

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward();
        opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            val_acc = accuracy(logits[data.val_mask], data.y[data.val_mask])
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1

        if bad >= patience:
            break

    # load best
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        tr_acc = accuracy(logits[data.train_mask], data.y[data.train_mask])
        va_acc = accuracy(logits[data.val_mask], data.y[data.val_mask])
        te_acc = accuracy(logits[data.test_mask], data.y[data.test_mask])
    return tr_acc, va_acc, te_acc


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser("GNN Benchmark (single-graph, full-batch)")
    parser.add_argument("--datasets", type=str, default="Physics,CS",  # Cora,Citeseer,Pubmed,Photo,Computers,Reddit，Physics,CS
                        help="Comma-separated dataset names")
    parser.add_argument("--models", type=str, default="GCN,SAGE,GAT,GIN",
                        help="Comma-separated model names")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--gat_heads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--respect_planetoid_split", action="store_true",
                        help="Keep the official Planetoid splits (Cora/Citeseer/Pubmed/Reddit).")
    parser.add_argument("--csv", type=str, default="", help="Optional path to save results as CSV.")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datasets = as_list(args.datasets)
    models = as_list(args.models)


    results = defaultdict(lambda: defaultdict(list))

    for ds_name in datasets:

        base_data = load_dataset(ds_name, respect_planetoid_split=args.respect_planetoid_split)
        in_dim, out_dim = base_data.num_node_features, int(base_data.y.max().item() + 1)

        for model_name in models:
            for r in range(args.runs):
                seed_all(args.seed + r)
                data = load_dataset(ds_name, respect_planetoid_split=args.respect_planetoid_split)


                if model_name == "GAT":
                    model = BUILDERS[model_name](in_dim, args.hidden, out_dim, layers=args.layers,
                                                 dropout=args.dropout, heads=args.gat_heads)
                else:
                    model = BUILDERS[model_name](in_dim, args.hidden, out_dim, layers=args.layers,
                                                 dropout=args.dropout)

                tr, va, te = train_fullbatch(
                    model, data, epochs=args.epochs, patience=args.patience,
                    lr=args.lr, weight_decay=args.weight_decay, device=device
                )
                results[ds_name][model_name].append({
                    "train_acc": tr, "val_acc": va, "test_acc": te
                })
                print(f"[{ds_name}][{model_name}][run {r + 1}/{args.runs}] "
                      f"Train: {tr:.4f}  Val: {va:.4f}  Test: {te:.4f}")


    print("\n" + "-" * 80)
    print("Mean ± Std (Test Accuracy, %)")
    header = ["Dataset"] + models
    row_fmt = "{:<12} " + " ".join(["{:>12}"] * len(models))
    print(row_fmt.format(*header))
    for ds_name in datasets:
        cells = [ds_name]
        for model_name in models:
            arr = np.array([d["test_acc"] for d in results[ds_name][model_name]]) * 100.0
            if len(arr) == 0:
                cells.append("  -  ")
            else:
                cells.append(f"{arr.mean():.2f}±{arr.std():.2f}")
        print(row_fmt.format(*cells))


    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset", "model", "run", "train_acc", "val_acc", "test_acc"])
            for ds_name in datasets:
                for model_name in models:
                    for i, d in enumerate(results[ds_name][model_name], 1):
                        writer.writerow([ds_name, model_name, i,
                                         f"{d['train_acc']:.6f}",
                                         f"{d['val_acc']:.6f}",
                                         f"{d['test_acc']:.6f}"])
        print(f"\nSaved detailed runs to: {args.csv}")


if __name__ == "__main__":
    main()
