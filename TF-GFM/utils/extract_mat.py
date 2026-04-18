import os
import numpy as np
import torch
from scipy.io import savemat, loadmat
from sklearn.decomposition import PCA
from sklearn.random_projection import GaussianRandomProjection
from torch_geometric.utils import to_scipy_sparse_matrix
from load_data import load_data  # 假设你已经定义了 load_data 函数


def process_features(features, n_components=64, min_dim=128):

    if features.shape[1] < 64:
        print(
            f"Feature dimension {features.shape[1]} < 64, applying Gaussian Random Projection to {min_dim} dimensions.")


        transformer = GaussianRandomProjection(n_components=min_dim)
        features = transformer.fit_transform(features)


    pca = PCA(n_components=n_components)
    features_reduced = pca.fit_transform(features)
    return features_reduced


def save_to_mat(dataset, output_dir, dataset_name, n_components=64, min_dim=128):

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)


    features = dataset.x.numpy()


    features_reduced = process_features(features, n_components=n_components, min_dim=min_dim)


    edge_index = dataset.edge_index.numpy()


    labels = dataset.y.numpy()


    if hasattr(dataset, 'slices'):
        slices_x = dataset.slices['x'].numpy()
        slices_edge_index = dataset.slices['edge_index'].numpy()
        slices_y = dataset.slices['y'].numpy()
    else:
        slices_x = np.array([0, len(dataset.x)])
        slices_edge_index = np.array([0, len(dataset.x)])
        slices_y = np.array([0, len(dataset.x)])

    data_dict = {
        'features': features_reduced,
        'edge_index': edge_index,
        'labels': labels,
        'slices_x': slices_x,
        'slices_edge_index': slices_edge_index,
        'slices_y': slices_y,
    }


    mat_filename = os.path.join(output_dir, f"{dataset_name}.mat")
    savemat(mat_filename, data_dict)
    print(f"Data saved as {mat_filename}")


if __name__ == "__main__":
    dataset_name = "ENZYMES"
    root_dir = "../dataset"
    output_dir = "../pca_data"


    ds = load_data(dataset_name, root=root_dir)

    save_to_mat(ds, output_dir, dataset_name, n_components=64, min_dim=128)
    data = loadmat(os.path.join(output_dir, f"{dataset_name}.mat"))
    print(data.keys())

