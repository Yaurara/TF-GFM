import warnings

from load_data import load_mat_data, load_data

warnings.filterwarnings("ignore", category=UserWarning, module="outdated")
warnings.filterwarnings("ignore", category=UserWarning, message=".*Weights only load failed.*")
import sys, json, random, argparse, logging
from tqdm import tqdm
from datetime import datetime
import torch.serialization
from preprompt import PrePrompt
from diff_graph import *
import torch
import scipy.sparse as sp
import logging, os, sys, json
from datetime import datetime


def coo_to_edge_index(coo_adj):
    coo = coo_adj.tocoo()
    row = torch.LongTensor(coo.row)
    col = torch.LongTensor(coo.col)
    edge_index = torch.stack([row, col], dim=0)
    return edge_index


def load_single_dataset(name):
    return load_data(name)


import os
import json
import yaml
import argparse


def load_config():
    parser = argparse.ArgumentParser("MDGPT Trainer")
    parser.add_argument(
        '--config_path',
        type=str,
        default='config.yaml',
        help='path to config file (.json or .yaml)'
    )
    args = parser.parse_args()

    full_path = os.path.abspath(args.config_path)
    if args.config_path.endswith(('.yaml', '.yml')):
        with open(args.config_path, 'r', encoding='utf-8') as f:
            cfg_dict = yaml.safe_load(f)
    elif args.config_path.endswith('.json'):
        with open(args.config_path, 'r', encoding='utf-8') as f:
            cfg_dict = json.load(f)
    else:
        raise ValueError("Config file must be .yaml or .json")

    for k, v in cfg_dict.items():
        setattr(args, k, v)

    return args, cfg_dict


def setup_logger(save_dir="./logs", level="INFO", name="MAIN", config_dict=None):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(save_dir, f"{name}_{timestamp}.log")

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))

    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', "%H:%M:%S")

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    if config_dict is not None:
        logger.info("=" * 80)
        logger.info("【CONFIGURATION】below is the full config used in this run:")
        pretty_cfg = json.dumps(config_dict, indent=4, ensure_ascii=False)
        for line in pretty_cfg.split("\n"):
            logger.info(line)
        logger.info("=" * 80)

    return logger


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def feat_alignment(X, edges):
    edge_src, edge_dst = edges[:, 0], edges[:, 1]
    num_edges = len(edge_src)

    X_transformed = X

    X_min, _ = torch.min(X_transformed, dim=0)
    X_max, _ = torch.max(X_transformed, dim=0)
    X_s = (X_transformed - X_min) / (X_max - X_min)

    smooth_coefficients = torch.zeros(X_transformed.shape[1])
    for k in range(X_transformed.shape[1]):
        differences = X_s[edge_src, k] - X_s[edge_dst, k]
        smooth_coefficients[k] = torch.sum(differences ** 2) / num_edges

    _, sorted_indices = torch.sort(smooth_coefficients)
    X_reordered = X_transformed[:, sorted_indices]
    return X_reordered


def load_all_datasets(args, device):
    features_list, adjs_list, diff_edge_list, diff_weights_list, edge_list = [], [], [], [], []
    for name in args.dataset_names:
        data = load_mat_data(name)
        features = data.x.to(torch.float32).to(device)
        edge_index = data.edge_index.cpu().numpy()

        num_nodes = features.size(0)
        adj = sp.coo_matrix(
            (np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
            shape=(num_nodes, num_nodes),
            dtype=np.float32
        )
        features_list.append(features)
        adjs_list.append(adj)
        edge_list.append(coo_to_edge_index(adj).to(device))
    return features_list, edge_list


def main():
    args, cfg_dict = load_config()
    logger = setup_logger(
        save_dir=args.log_dir,
        level="INFO",
        name="TRAIN",
        config_dict=cfg_dict
    )
    seed_all(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loaded config from {args.config_path}")
    logger.info(f"Using device: {device}")
    features_list, edge_list = load_all_datasets(args, device)

    logger.info(f"Initializing PrePrompt model...")
    model = PrePrompt(args.unify_dim, args.hid_units,
                      args.combinetype, len(features_list), drop_out=args.drop_out, mask_rate=args.mask_rate).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2_coef)
    best_loss, patience, cnt_wait = 1e9, args.patience, 0
    pr = tqdm(range(args.epochs), desc="Training")

    for _ in pr:
        model.train()
        loss = model(edge_list, features_list)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if loss.item() < best_loss:
            best_loss, cnt_wait = loss.item(), 0
            import os
            save_dir = "./model_save"
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{args.save_name}")
            torch.save(model.state_dict(), save_path)
        else:
            cnt_wait += 1
        if cnt_wait >= patience:
            break
        pr.set_description(f"Training Loss: {loss.item():.6f}")

    logger.info(f"Model saved to {args.save_name}")
    logger.info(f"Training done. Best loss = {best_loss:.6f}")


if __name__ == "__main__":
    main()
