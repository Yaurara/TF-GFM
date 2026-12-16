import os
import torch
import random
import numpy as np
from ..load_data import load_mat_data

def seed_all(seed: int):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def generate_fewshot_splits(
    dataset_name: str,
    root_dir: str = "../pca_data",
    output_root: str = "./fewshot",
    shot_list=(1, 5, 10),
    num_trials: int = 50,
):

    print(f"[Info] Loading dataset: {dataset_name}")
    data = load_mat_data(dataset_name, root_dir=root_dir)

    labels = data.y.cpu().numpy().astype(int)
    num_classes = len(np.unique(labels))
    print(f"[Info] Classes: {num_classes}, Samples: {len(labels)}")

    num_nodes = len(labels)
    
    valid_indices = np.arange(1000, num_nodes - 1000)
    
    class_indices = {
        c: valid_indices[labels[valid_indices] == c]
        for c in range(num_classes)
    }

    base_dir = os.path.join(output_root, dataset_name)
    os.makedirs(base_dir, exist_ok=True)

    for n_shot in shot_list:
        print(f"\n[Generate] {dataset_name} {n_shot}-shot ...")

        for trial in range(1, num_trials + 1):
            seed_all(trial)
            selected_indices, selected_labels = [], []

            for c in range(num_classes):
                idx_c = class_indices[c]
                if len(idx_c) < n_shot:
                    raise ValueError(f"Class {c} has fewer than {n_shot} samples, only {len(idx_c)} are available.")
                chosen = np.random.choice(idx_c, size=n_shot, replace=False)
                selected_indices.extend(chosen.tolist())
                selected_labels.extend([c] * n_shot)


            idx_tensor = torch.tensor(selected_indices, dtype=torch.long)
            label_tensor = torch.tensor(selected_labels, dtype=torch.long)


            save_dir = os.path.join(base_dir, f"{n_shot}-shot", str(trial))
            os.makedirs(save_dir, exist_ok=True)

            torch.save(idx_tensor, os.path.join(save_dir, "idx.pt"))
            torch.save(label_tensor, os.path.join(save_dir, "labels.pt"))

        print(f"[Done] {n_shot}-shot splits saved under {base_dir}/{n_shot}-shot/")


if __name__ == "__main__":
    datasets = ["WikiCS", "ogbn-arxiv", "Reddit", "PubMed", "FacebookPage","Flickr","Computers","Physics"]

    for name in datasets:
        generate_fewshot_splits(
            dataset_name=name,
            root_dir="../../pca_data",
            output_root="../../",
            shot_list=(1, 5, 10),
            num_trials=50
        )
