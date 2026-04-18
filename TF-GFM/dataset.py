
from torch_geometric.data import InMemoryDataset, Data
from sklearn.preprocessing import LabelEncoder


class OurFacebookPageDataset(InMemoryDataset):
    def __init__(self, root, name, transform=None, pre_transform=None):
        self.name = name.lower()
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return [
            f"{self.name}_target.csv",
            f"{self.name}_edges.csv",
            f"{self.name}_features.json",
        ]

    @property
    def processed_file_names(self):
        return [f"{self.name}_data.pt"]

    def download(self):
        pass

    def process(self):

        target_df = pd.read_csv(os.path.join(self.raw_dir, f"{self.name}_target.csv"))

        if "page_type" in target_df.columns:

            le = LabelEncoder()
            y = torch.tensor(le.fit_transform(target_df["page_type"]), dtype=torch.long)
            print("类别映射：", dict(zip(le.classes_, le.transform(le.classes_))))
        else:

            y = torch.tensor(target_df["target"].values, dtype=torch.long)


        with open(os.path.join(self.raw_dir, f"{self.name}_features.json"), "r") as f:
            features = json.load(f)

        all_ids = set()
        for v in features.values():
            all_ids.update(v)
        id_map = {fid: i for i, fid in enumerate(sorted(all_ids))}
        feat_dim = len(id_map)

        num_nodes = len(features)
        x = torch.zeros((num_nodes, feat_dim), dtype=torch.float)
        for k, v in features.items():
            node_id = int(k)
            for fid in v:
                x[node_id, id_map[fid]] = 1.0


        edge_df = pd.read_csv(os.path.join(self.raw_dir, f"{self.name}_edges.csv"))
        edge_index = torch.tensor(edge_df.values.T, dtype=torch.long)


        data = Data(x=x, edge_index=edge_index, y=y)


        torch.save(self.collate([data]), self.processed_paths[0])


import os
import json
import torch
import pandas as pd
from torch_geometric.data import InMemoryDataset, Data


class LastFMDataset(InMemoryDataset):
    def __init__(self, root, name, transform=None, pre_transform=None):
        self.name = name.lower()
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return [
            f"{self.name}_target.csv",
            f"{self.name}_edges.csv",
            f"{self.name}_features.json",
        ]

    @property
    def processed_file_names(self):
        return [f"{self.name}_data.pt"]

    def download(self):

        pass

    def process(self):

        target_df = pd.read_csv(os.path.join(self.raw_dir, f"{self.name}_target.csv"))
        y = torch.tensor(target_df["target"].values, dtype=torch.long)


        with open(os.path.join(self.raw_dir, f"{self.name}_features.json"), "r") as f:
            features = json.load(f)

        all_ids = set()
        for v in features.values():
            all_ids.update(v)
        id_map = {fid: i for i, fid in enumerate(sorted(all_ids))}
        feat_dim = len(id_map)

        num_nodes = len(features)
        x = torch.zeros((num_nodes, feat_dim), dtype=torch.float)
        for k, v in features.items():
            node_id = int(k)
            for fid in v:
                x[node_id, id_map[fid]] = 1.0


        edge_df = pd.read_csv(os.path.join(self.raw_dir, f"{self.name}_edges.csv"))
        edge_index = torch.tensor(edge_df.values.T, dtype=torch.long)


        data = Data(x=x, edge_index=edge_index, y=y)


        torch.save(self.collate([data]), self.processed_paths[0])


import os
import torch
from torch_geometric.data import InMemoryDataset, Data
from pykeen.datasets import WN18RR as PyKEEN_WN18RR


class WN18RRDataset(InMemoryDataset):
    def __init__(self, root, transform=None, pre_transform=None):
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):

        return ["train.txt", "valid.txt", "test.txt"]

    @property
    def processed_file_names(self):
        return ["data.pt"]

    def download(self):

        self.pykeen_dataset = PyKEEN_WN18RR(create_inverse_triples=False)

    def process(self):

        dataset = PyKEEN_WN18RR(create_inverse_triples=False)
        train_triples = dataset.training.mapped_triples
        valid_triples = dataset.validation.mapped_triples
        test_triples = dataset.testing.mapped_triples


        all_triples = torch.cat([train_triples, valid_triples, test_triples], dim=0)
        heads, rels, tails = all_triples[:, 0], all_triples[:, 1], all_triples[:, 2]

        edge_index = torch.stack([heads, tails], dim=0)
        edge_type = rels

        data = Data(
            edge_index=edge_index,
            edge_type=edge_type,
            num_nodes=dataset.num_entities,
            num_relations=dataset.num_relations
        )


        torch.save(self.collate([data]), self.processed_paths[0])
