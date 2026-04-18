import random
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="outdated")
warnings.filterwarnings("ignore", message=".*TypedStorage is deprecated.*")

import sys, os, json, yaml, argparse, logging
from datetime import datetime
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx


from utils import process
from preprompt import PrePrompt
from load_data import load_mat_data


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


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


def load_config():
    parser = argparse.ArgumentParser("Tester")
    parser.add_argument('--config_path', type=str, default='config.yaml')
    args = parser.parse_args()

    if args.config_path.endswith(('.yaml', '.yml')):
        cfg_dict = yaml.safe_load(open(args.config_path, 'r', encoding='utf-8'))
    elif args.config_path.endswith('.json'):
        cfg_dict = json.load(open(args.config_path, 'r', encoding='utf-8'))
    else:
        raise ValueError("Config file must be .yaml or .json")

    for k, v in cfg_dict.items():
        setattr(args, k, v)

    return args, cfg_dict


def load_tset_datasets(name, device):
    data = load_mat_data(name)
    features = data.x.to(torch.float32).to(device)
    return features, data.edge_index.to(device), data.y.to(device)


def build_prototypes(node_embs, idx_train, train_lbls, edge_index, tau=0.1):
    device = node_embs.device
    N = node_embs.size(0)

    ei = edge_index.cpu().numpy()
    row, col = ei[0], ei[1]
    nbr1 = [[] for _ in range(N)]
    for u, v in zip(row, col):
        nbr1[u].append(v)

    def two_hop(u):
        s = set()
        for v in nbr1[u]:
            s.update(nbr1[v])
        s.discard(u)
        return list(s)

    class_proto = {}
    for cls in torch.unique(train_lbls):
        seeds = idx_train[train_lbls == cls].tolist()
        reps = []
        for u in seeds:
            neigh = two_hop(int(u))
            u_emb = node_embs[u].unsqueeze(0)
            if len(neigh) > 0:
                neigh_t = torch.tensor(neigh, device=device)
                sim = (u_emb @ node_embs[neigh_t].T).squeeze(0)
                weights = torch.softmax(sim / tau, dim=0)
                reps.append((weights.unsqueeze(1) * node_embs[neigh_t]).sum(dim=0))
            else:
                reps.append(u_emb.squeeze(0))

        class_proto[int(cls)] = torch.stack(reps)
    return class_proto



def predict_with_prototypes(node_embs, class_proto, idx_nodes):
    device = node_embs.device
    emb = node_embs[idx_nodes]


    compressed_proto = compress_class_prototypes(class_proto)

    cls_list = sorted(compressed_proto.keys())
    proto_mat = torch.stack(
        [compressed_proto[c] for c in cls_list], dim=0
    ).to(device)

    scores = emb @ proto_mat.T
    probs = torch.softmax(scores, dim=1)
    preds = probs.argmax(dim=1)

    return preds, probs, cls_list


def find_cutoff_by_gradient(similarities,
                            energy_threshold=0.6,
                            logger=None):

        total_sim = similarities.sum().item()
        cumsum_sim = torch.cumsum(similarities, dim=0)
        cumsum_ratio = cumsum_sim / total_sim
        exceed_mask = cumsum_ratio >= energy_threshold

        if exceed_mask.any():
            cutoff_k = exceed_mask.nonzero(as_tuple=True)[0][0].item() + 1
        else:
            cutoff_k = n
        if logger:
            actual_ratio = cumsum_ratio[cutoff_k - 1].item()
            logger.info(
                f"k={cutoff_k}, "
                f"actual_ratio: {actual_ratio:.3f}, "
                f"energy_threshold: ={energy_threshold:.3f}"
            )

        return cutoff_k



def expand_prototypes_adaptive(multi_embs, proto_list, idx_val,
                               min_k=3, max_k=50,
                               method='',
                               gradient_threshold=None,
                               gradient_std=1.5,
                               ratio_threshold=3.0,
                               energy_threshold=0.6,
                               logger=None):

    K = len(multi_embs)
    device = multi_embs[0].device
    idx_val = torch.tensor(list(idx_val), device=device)

    all_preds = []
    all_probs = []
    for k in range(K):
        emb = multi_embs[k][idx_val]
        scores_list = []
        cls_list = sorted(proto_list[k].keys())

        for c in cls_list:
            reps = proto_list[k][c]
            proto = reps.mean(dim=0)
            proto = F.normalize(proto, p=2, dim=-1)
            scores_list.append((emb @ proto.unsqueeze(1)).squeeze(1).unsqueeze(1))

        scores = torch.cat(scores_list, dim=1)
        probs = torch.softmax(scores, dim=1)
        preds = probs.argmax(dim=1)

        all_preds.append(preds)
        all_probs.append(probs)

    all_preds = torch.stack(all_preds, dim=0)  # [K, Nv]
    all_probs = torch.stack(all_probs, dim=0)  # [K, Nv, C]


    agree_mask = (all_preds == all_preds[0]).all(dim=0)
    agree_idx = idx_val[agree_mask]
    avg_probs = all_probs[:, agree_mask].mean(dim=0)
    final_pred = avg_probs.argmax(dim=1)

    new_support = {}
    class_k_stats = {}

    for c in range(avg_probs.size(1)):
        cls_mask = final_pred == c
        num_nodes = cls_mask.sum().item()

        if num_nodes == 0:
            continue

        cls_probs = avg_probs[:, c][cls_mask]
        cls_nodes = agree_idx[cls_mask]

        sorted_probs, sorted_indices = torch.sort(cls_probs, descending=True)


        adaptive_k = find_cutoff_by_gradient(
            sorted_probs,
            min_k=min_k,
            max_k=max_k,
            method=method,
            gradient_threshold=gradient_threshold,
            gradient_std=gradient_std,
            ratio_threshold=ratio_threshold,
            energy_threshold=energy_threshold,
            logger=logger
        )


        selected_indices = sorted_indices[:adaptive_k]
        new_support[c] = cls_nodes[selected_indices]
        class_k_stats[c] = adaptive_k

        if logger:
            total_sim = sorted_probs.sum().item()
            topk_sim = sorted_probs[:adaptive_k].sum().item()
            ratio = topk_sim / total_sim if total_sim > 0 else 0
            logger.info(
                f"    Class {c}: num_nodes: {num_nodes} adaptive_k: {adaptive_k} 个 "
                f"(ratio: {ratio:.3f}, "
                f"probs: {sorted_probs[0]:.4f} -> {sorted_probs[adaptive_k - 1]:.4f})"
            )

    return new_support, class_k_stats


def compress_class_prototypes(class_proto, normalize=True):

    compressed_proto = {}
    for c, reps in class_proto.items():
        proto = reps.mean(dim=0)
        if normalize:
            proto = F.normalize(proto, p=2, dim=-1)
        compressed_proto[c] = proto
    return compressed_proto

@torch.no_grad()
def select_radius_by_best_acc(
    node_embs: torch.Tensor,
    idx_calib,
    class_proto: dict,
    calib_labels: torch.Tensor,
    r_grid,
    acc_mode: str = "all",
):
    device = node_embs.device
    if not isinstance(idx_calib, torch.Tensor):
        idx_calib = torch.tensor(list(idx_calib), device=device)
    else:
        idx_calib = idx_calib.to(device)

    q = F.normalize(node_embs[idx_calib], p=2, dim=-1)  # [Q,D]
    calib_labels = calib_labels.to(device)


    cls_list = sorted(class_proto.keys())
    centers = []
    for c in cls_list:
        reps = F.normalize(class_proto[c].to(device), p=2, dim=-1)
        center = F.normalize(reps.mean(dim=0), p=2, dim=-1)
        centers.append(center)
    centers = F.normalize(torch.stack(centers, dim=0), p=2, dim=-1)

    dist = (1.0 - (q @ centers.t())).clamp(0.0, 2.0)
    Qn = dist.size(0)

    best_r, best_acc = None, -1.0

    for r in r_grid:
        r = float(r)
        A = dist <= r
        cnt = A.sum(dim=1)
        ex = (cnt == 1)

        if ex.any():
            pred_j = dist[ex].argmin(dim=1)
            pred_c = torch.tensor(cls_list, device=device)[pred_j]
            correct = (pred_c == calib_labels[ex]).float().sum().item()
        else:
            correct = 0.0

        if acc_mode == "in":
            denom = ex.float().sum().item()
            acc = correct / denom if denom > 0 else 0.0
        else:
            acc = correct / float(Qn)

        if acc > best_acc:
            best_acc = acc
            best_r = r

    return best_r, best_acc



@torch.no_grad()
def calculate_ktc_1shot_expand(
        node_embs: torch.Tensor,
        idx_query,
        class_proto: dict,
        quantile_q: float = 0.8,
        query_labels: torch.Tensor = None,
        r_fixed: float = None,
):

    device = node_embs.device


    if not isinstance(idx_query, torch.Tensor):
        idx_query = torch.tensor(list(idx_query), device=device)
    else:
        idx_query = idx_query.to(device)

    Qn = idx_query.numel()
    if Qn == 0 or len(class_proto) == 0:
        return {}, 0.0, 0.0, {
            "overlap_rate": 0.0,
            "uncovered_rate": 1.0,
            "radii": {},
            "exclusive_correct_rate": 0.0,
        }


    if query_labels is not None:
        if not isinstance(query_labels, torch.Tensor):
            query_labels = torch.tensor(query_labels, device=device)
        query_labels = query_labels.to(device)
        if query_labels.numel() != Qn:
            raise ValueError(f"query_labels length ({query_labels.numel()}) must match query size ({Qn}).")


    cls_list = sorted(class_proto.keys())
    centers = []
    radii = []
    radii_dict = {}

    for c in cls_list:
        reps = class_proto[c].to(device)
        reps = F.normalize(reps, p=2, dim=-1)
        center = F.normalize(reps.mean(dim=0), p=2, dim=-1)
        centers.append(center)

        if r_fixed is not None:
            r_c = float(r_fixed)
        else:
            d_pc = (1.0 - (reps @ center)).clamp(0.0, 2.0)
            r_c = float(torch.quantile(d_pc, quantile_q).item())


        if r_c < 0:
            r_c = 0.0

        radii.append(r_c)
        radii_dict[int(c)] = float(r_c)

    centers = torch.stack(centers, dim=0)
    radii = torch.tensor(radii, device=device, dtype=node_embs.dtype)


    query_embs = F.normalize(node_embs[idx_query], p=2, dim=-1)
    dist = 1.0 - (query_embs @ centers.T)
    dist = dist.clamp(0.0, 2.0)
    A_mask = dist <= radii
    cover_cnt = A_mask.sum(dim=1)


    E_mask = A_mask & (cover_cnt == 1).unsqueeze(1)


    ktc_per_class = {}
    numer_total = 0.0

    for j, c in enumerate(cls_list):
        if query_labels is None:

            ktc_per_class[int(c)] = 0.0
            continue

        denom = (query_labels == int(c)).sum().item()
        if denom == 0:
            ktc_per_class[int(c)] = 0.0
            continue

        numer = ((query_labels == int(c)) & E_mask[:, j]).sum().item()
        ktc_per_class[int(c)] = float(numer) / float(denom)
        numer_total += float(numer)


    if query_labels is None:
        ktc_mean = 0.0
    else:
        valid = [v for c, v in ktc_per_class.items() if (query_labels == int(c)).sum().item() > 0]
        ktc_mean = float(np.mean(valid)) if len(valid) > 0 else 0.0


    ktc_union = (E_mask.any(dim=1).float().sum().item()) / float(Qn)

    overlap_rate = ((cover_cnt >= 2).float().sum().item()) / float(Qn)
    uncovered_rate = ((cover_cnt == 0).float().sum().item()) / float(Qn)


    return ktc_per_class, ktc_mean, float(ktc_union), stats



def main():
    args, cfg_dict = load_config()
    logger = setup_logger(save_dir=args.log_dir, name="ProtoEval", config_dict=cfg_dict)
    seed_all(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # Load model
    path = "./model_save/" + args.save_name
    model = PrePrompt(args.unify_dim, args.hid_units, type=args.combinetype,
                      num_sources=6, mask_rate=args.mask_rate, drop_out=args.drop_out).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    print(f"[✔] Loaded pretrained model from {path}")

    all_dataset_results = {}

    for test_name in args.test_datasets:
        logger.info(f"\n{'#'*80}\n[Info] Evaluating on {test_name}")

        features, edge_index, labels = load_tset_datasets(test_name, device)
        idx_test = range(features.size(0)-1000, features.size(0))
        idx_val = range(0, 1000)

        with torch.no_grad():
            multi_embs = [model.embed(edge_index, features)]

        multi_embs = [F.normalize(e, p=2, dim=-1) for e in multi_embs]

        accs = []
        ktc_means = []
        ktc_unions = []
        ktc_overlaps = []
        ktc_uncovered = []

        all_k_stats = []


        min_k = args.min_k
        max_k = args.max_k
        cutoff_method = args.cutoff_method
        gradient_threshold = args.gradient_threshold
        gradient_std = args.gradient_std
        ratio_threshold = args.ratio_threshold
        energy_threshold = args.energy_threshold

        for shotnum in args.few_shot_num:
            for i in range(1, args.seed_num+1):

                idx_train = torch.load(f"../pca_data/few-shot/{test_name}/{shotnum}-shot/{i}/idx.pt", map_location=device)
                train_lbls = torch.load(f"../pca_data/few-shot/{test_name}/{shotnum}-shot/{i}/labels.pt", map_location=device).squeeze()

                proto_list = [build_prototypes(emb, idx_train, train_lbls, edge_index) for emb in multi_embs]

                extra_nodes, class_k_stats = expand_prototypes_adaptive(
                    multi_embs, proto_list, idx_val,
                    min_k=min_k,
                    max_k=max_k,
                    method=cutoff_method,
                    gradient_threshold=gradient_threshold,
                    gradient_std=gradient_std,
                    ratio_threshold=ratio_threshold,
                    energy_threshold=energy_threshold,
                    logger=logger
                )

                all_k_stats.append(class_k_stats)
                avg_k = np.mean(list(class_k_stats.values()))
                logger.info(f"  [Seed {i}] avg_k: {avg_k:.1f} ,  {class_k_stats}")


                for k in range(len(multi_embs)):
                    for cls in extra_nodes:
                        new = multi_embs[k][extra_nodes[cls]]
                        proto_list[k][cls] = torch.cat([proto_list[k][cls], new], dim=0)


                r_grid = [i / 100 for i in range(5, 101, 1)]
                r_star, acc_star = select_radius_by_best_acc(
                    node_embs=multi_embs[0],
                    idx_calib=idx_val,
                    class_proto=proto_list[0],
                    calib_labels=labels[idx_val],
                    r_grid=r_grid,
                    acc_mode="all",
                )
                logger.info(f"  [Seed {i}] RadiusCalib: r*={r_star:.2f}, ACC_calib={acc_star:.4f}")


                ktc_per_class, ktc_mean, ktc_union, ktc_stats = calculate_ktc_1shot_expand(
                    node_embs=multi_embs[0],
                    idx_query=idx_test,
                    class_proto=proto_list[0],

                    query_labels=labels[idx_test],
                    r_fixed=r_star,
                )

                ktc_means.append(ktc_mean)
                ktc_unions.append(ktc_union)
                ktc_overlaps.append(ktc_stats.get('overlap_rate', 0.0))
                ktc_uncovered.append(ktc_stats.get('uncovered_rate', 1.0))

                logger.info(
                    f"  [Seed {i}] KTC(macro_ex)={ktc_mean:.4f} | KTC(union)={ktc_union:.4f} | ex_correct={ktc_stats.get('exclusive_correct_rate',0.0):.4f} | "
                    f"overlap={ktc_overlaps[-1]:.4f} | uncovered={ktc_uncovered[-1]:.4f}"
                )


                model_accs = []
                for k in range(len(multi_embs)):
                    preds, probs, cls_order = predict_with_prototypes(multi_embs[k], proto_list[k], idx_test)
                    cls_tensor = torch.tensor(cls_order, device=device)
                    pred_labels = cls_tensor[preds]
                    acc = (pred_labels == labels[idx_test]).float().mean()*100
                    model_accs.append(acc.item())

                accs.append(np.mean(model_accs))


        all_k_values = []
        for stats in all_k_stats:
            all_k_values.extend(stats.values())

        mean_acc = np.mean(accs)
        std_acc = np.std(accs)

        mean_ktc = np.mean(ktc_means) if len(ktc_means) > 0 else 0.0
        std_ktc = np.std(ktc_means) if len(ktc_means) > 0 else 0.0
        mean_ktc_union = np.mean(ktc_unions) if len(ktc_unions) > 0 else 0.0
        std_ktc_union = np.std(ktc_unions) if len(ktc_unions) > 0 else 0.0

        logger.info(
            f"[FINAL] {test_name} {shotnum}-shot → "
            f"ACC {mean_acc:.2f} ± {std_acc:.2f} | "
            f"KTC(macro_ex) {mean_ktc:.4f} ± {std_ktc:.4f} | "
            f"KTC(union) {mean_ktc_union:.4f} ± {std_ktc_union:.4f}"
        )

        all_dataset_results[test_name] = {
            "shot": shotnum,
            "mean": mean_acc,
            "std": std_acc,
            "ktc_mean": mean_ktc,
            "ktc_std": std_ktc,
            "ktc_union_mean": mean_ktc_union,
            "ktc_union_std": std_ktc_union
        }

        logger.info("\n" + "=" * 80)
        logger.info("[SUMMARY] All Dataset Results")

        for name, res in all_dataset_results.items():
            logger.info(
                f"{name:15s} | {res['shot']}-shot | "
                f"ACC {res['mean']:.2f} ± {res['std']:.2f} | "
                f"KTC(macro_ex) {res['ktc_mean']:.4f} ± {res['ktc_std']:.4f} | "
                f"KTC(union) {res['ktc_union_mean']:.4f} ± {res['ktc_union_std']:.4f}"
            )

        logger.info("=" * 80)


if __name__ == "__main__":
    main()
