import os
import torch
import numpy as np
from sklearn.decomposition import PCA
from torch_geometric.data import Data
from load_data import load_data  # 请确保你的 `load_data` 方法已正确导入


def pca_on_pyg_dataset(dataset, n_components=128):

    original_features = dataset.data.x.numpy()


    pca = PCA(n_components=n_components)
    reduced_features = pca.fit_transform(original_features)


    dataset.data.x = torch.FloatTensor(reduced_features)

    return dataset


def process_and_save_datasets(dataset_names, input_dir, output_dir, n_components=128):

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for name in dataset_names:

        dataset = load_data(os.path.join(input_dir, name))


        reduced_dataset = pca_on_pyg_dataset(dataset, n_components)


        save_path = os.path.join(output_dir, f"{name}_pca.pt")
        torch.save(reduced_dataset, save_path)
        print(f"PCA processed and saved for {name} to {save_path}")


if __name__ == "__main__":
    dataset_names = [
        "bbbp", "CiteSeer", "COLLAB", "Computers", "Cora", "cornell", "DD", "ENZYMES", "FacebookPage",
        "FB15k_237", "Flickr", "hiv", "IMDB-MULTI", "lastfm", "muv", "NCI1", "NELL", "ogbn_arxiv",
        "pcba", "Photo", "processed", "PROTEINS", "PubMed", "raw", "Reddit", "toxcast", "Twitch",
        "WebKB", "WikiCS", "WN18RR"
    ]

    input_dir = './datasets'
    output_dir = './processed_datasets'

    process_and_save_datasets(dataset_names, input_dir, output_dir, n_components=128)
