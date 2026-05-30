import json
import os
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch_geometric.data import Data

from utils.Setup import trans_to_cuda


def _load_degree_map(path: str, num_users: int) -> np.ndarray:
    degrees = np.zeros(num_users, dtype=np.float32)
    try:
        data = np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.float32)
    except Exception as e:
        print(f"[Error] Failed to load {path} via np.loadtxt: {e}")
        return degrees

    if data.size == 0:
        return degrees
    if data.ndim == 1:
        data = data[None, :]

    nodes = data[:, 0].astype(np.int64)
    vals = data[:, 1]

    valid_mask = nodes < num_users
    degrees[nodes[valid_mask]] = vals[valid_mask]
    
    return degrees


def get_user_degrees_cpu(args):
    num_users = args.user_num
    
    path_soc = getattr(args, "social_degree_path", None)
    if not path_soc and hasattr(args, "graph_path"):
        path_soc = os.path.join(os.path.dirname(args.graph_path), "social_degree.csv")
    
    soc_arr = _load_degree_map(path_soc, num_users)
    
    path_int = getattr(args, "interaction_degree_path", None)
    if not path_int and hasattr(args, "graph_path"):
        path_int = os.path.join(os.path.dirname(args.graph_path), "interaction_degree.csv")
        
    int_arr = _load_degree_map(path_int, num_users)

    soc_arr = np.log1p(soc_arr)
    int_arr = np.log1p(int_arr)

    return soc_arr, int_arr


class CascadeData(Dataset):
    def __init__(self, args, dataPath, soc_degrees, int_degrees):
        self.max_len = int(args.max_len)
        self.EOS = int(args.user_num) - 1
        self.dis_matrix = load_distance_matrix(args)
        
        with open(dataPath, "r") as cas_file:
            raw = json.load(cas_file)

        maxL = self.max_len + 1
        
        self.cascade_ids = []
        self.cascade_soc = []
        self.cascade_int = []
        self.cascade_raw = []

        for item in raw:
            cas = item["cascade"]
            cas = cas + [self.EOS]

            if len(cas) > maxL:
                cas = cas[:maxL]
            self.cascade_raw.append(cas)

            cur_soc_deg = soc_degrees[cas]
            cur_int_deg = int_degrees[cas]

            t_ids = torch.as_tensor(cas, dtype=torch.long)
            t_soc = torch.as_tensor(cur_soc_deg, dtype=torch.float32)
            t_int = torch.as_tensor(cur_int_deg, dtype=torch.float32)

            pad_len = maxL - t_ids.numel()
            if pad_len > 0:
                t_ids = F.pad(t_ids, (0, pad_len), value=0)
                t_soc = F.pad(t_soc, (0, pad_len), value=0) 
                t_int = F.pad(t_int, (0, pad_len), value=0)

            self.cascade_ids.append(t_ids)
            self.cascade_soc.append(t_soc)
            self.cascade_int.append(t_int)

    def get_dis(self, seq_list):
        if self.dis_matrix is None:
            return None
        if len(seq_list) == 0:
            size_k = self.max_len
            return torch.full((size_k, size_k), float(self.EOS), dtype=torch.float32)
        indices = torch.tensor(seq_list, dtype=torch.long)
        dis_mat = torch.index_select(self.dis_matrix, 0, indices)
        dis_mat = torch.index_select(dis_mat, 1, indices)
        dis_mat = dis_mat.to(torch.float32)

        size_k = self.max_len
        dis_matrix = torch.full((size_k, size_k), float(self.EOS), dtype=torch.float32)

        l = min(dis_mat.size(0), size_k)
        dis_matrix[:l, :l] = dis_mat
        return dis_matrix

    def __len__(self) -> int:
        return len(self.cascade_ids)

    def __getitem__(self, idx: int) -> dict:
        dis_m = None
        if self.dis_matrix is not None:
            cas_raw = self.cascade_raw[idx]
            cas_raw = cas_raw[:-1] if len(cas_raw) > 0 else cas_raw
            dis_m = self.get_dis(cas_raw)
        return {
            "cascade": self.cascade_ids[idx],
            "soc_deg": self.cascade_soc[idx],
            "int_deg": self.cascade_int[idx],
            "dis_matrix": dis_m,
        }


def create_dataloaders(args):
    soc_degrees, int_degrees = get_user_degrees_cpu(args)

    train_dataset = CascadeData(args, args.cascade_train_path, soc_degrees, int_degrees)
    val_dataset = CascadeData(args, args.cascade_valid_path, soc_degrees, int_degrees)
    test_dataset = CascadeData(args, args.cascade_test_path, soc_degrees, int_degrees)

    train_sampler = RandomSampler(train_dataset)
    val_sampler = SequentialSampler(val_dataset)
    test_sampler = SequentialSampler(test_dataset)

    pin = torch.cuda.is_available()
    num_workers = int(getattr(args, "num_workers", 0))
    persistent = bool(num_workers > 0)

    common = dict(batch_size=args.batch_size, pin_memory=pin, 
                  num_workers=num_workers, persistent_workers=persistent)

    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, **common)
    val_dataloader = DataLoader(val_dataset, sampler=val_sampler, **common)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, **common)
    
    return train_dataloader, val_dataloader, test_dataloader


def dataProcess(args, data):
    cas_pad = data["cascade"]
    soc_pad = data["soc_deg"] 
    int_pad = data["int_deg"]
    dis_pad = data.get("dis_matrix", None)

    cascade = trans_to_cuda(cas_pad[:, :-1]).contiguous()
    batch_soc_deg = trans_to_cuda(soc_pad[:, :-1]).contiguous()
    batch_int_deg = trans_to_cuda(int_pad[:, :-1]).contiguous()
    
    label = trans_to_cuda(cas_pad[:, 1:]).contiguous().view(-1)
    cas_mask = (cascade == 0)

    dis = None
    if dis_pad is not None:
        dis = trans_to_cuda(dis_pad).contiguous()
        seq_len = cascade.size(1)
        dis = dis[:, :seq_len, :seq_len]
    
    return cascade, cas_mask, label, batch_soc_deg, batch_int_deg, dis


def _load_edge_index_from_txt(path: str) -> torch.Tensor | None:
    if not os.path.exists(path):
        return None
    try:
        arr = np.loadtxt(path, delimiter=",", dtype=np.int64)
        if arr.size == 0: return None
        if arr.ndim == 1: arr = arr[None, :]
        edge_index = torch.from_numpy(arr).t().contiguous()
    except Exception:
        edges = []
        with open(path, "r") as handle:
            for line in handle:
                line = line.strip()
                if not line: continue
                a, b = line.split(",")
                edges.append((int(a), int(b)))
        if len(edges) == 0: return None
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return edge_index


def _resolve_distance_path(args) -> str | None:
    candidates = []

    distance_path = getattr(args, "distance_path", None)
    if distance_path is None:
        distance_path = getattr(args, "dis_path", None)

    if distance_path:
        candidates.append(distance_path)
        stem, ext = os.path.splitext(distance_path)
        if ext.lower() == ".npy":
            candidates.append(stem + ".npz")
        elif ext.lower() == ".npz":
            candidates.append(stem + ".npy")

    if hasattr(args, "graph_path"):
        base_dir = os.path.dirname(args.graph_path)
        candidates.extend(
            [
                os.path.join(base_dir, "distance_u8.npz"),
                os.path.join(base_dir, "distance.npz"),
                os.path.join(base_dir, "distance.npy"),
            ]
        )

    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        if os.path.exists(path):
            return path

    return candidates[0] if candidates else None


def _read_distance_array(distance_path: str) -> np.ndarray:
    loaded = np.load(distance_path, allow_pickle=False)

    if isinstance(loaded, np.lib.npyio.NpzFile):
        if "data" in loaded.files and "codebook" in loaded.files:
            code = loaded["data"]
            codebook = loaded["codebook"]
            arr = codebook[code]
            loaded.close()
            return arr

        key = "distance" if "distance" in loaded.files else loaded.files[0]
        arr = loaded[key]
        loaded.close()
        return arr

    return loaded


def load_distance_matrix(args):
    distance_path = _resolve_distance_path(args)

    if not distance_path or (not os.path.exists(distance_path)):
        print(f"[Warning] Distance matrix not found: {distance_path}, StrSphere will be disabled.")
        return None

    distance_matrix = _read_distance_array(distance_path)
    
    if np.issubdtype(distance_matrix.dtype, np.floating):
        distance_matrix = distance_matrix.astype(np.float32, copy=False)
    elif np.issubdtype(distance_matrix.dtype, np.integer):
        min_v = int(distance_matrix.min())
        max_v = int(distance_matrix.max())
        if min_v >= 0 and max_v <= np.iinfo(np.uint16).max:
            distance_matrix = distance_matrix.astype(np.int32, copy=False)
        else:
            distance_matrix = distance_matrix.astype(np.int32, copy=False)
    else:
        distance_matrix = distance_matrix.astype(np.float32, copy=False)

    distance_tensor = torch.from_numpy(np.ascontiguousarray(distance_matrix))
    return distance_tensor


def GraphLoad(args):
    friend_net = args.graph_path
    social_edge_index = _load_edge_index_from_txt(friend_net)
    if social_edge_index is None:
        raise FileNotFoundError(f"Graph file not found or empty: {friend_net}")

    graph_social = Data(
        edge_index=social_edge_index,
        edge_attr=torch.ones(social_edge_index.size(1), dtype=torch.float32),
    )

    interaction_path = getattr(args, "interaction_path", None)
    if interaction_path is None:
        base_dir = os.path.dirname(friend_net)
        interaction_path = os.path.join(base_dir, "interaction.txt")

    interaction_edge_index = _load_edge_index_from_txt(interaction_path)
    if interaction_edge_index is None:
        interaction_edge_index = social_edge_index

    graph_interaction = Data(
        edge_index=interaction_edge_index,
        edge_attr=torch.ones(interaction_edge_index.size(1), dtype=torch.float32),
    )

    return graph_social, graph_interaction


_TRIL_CACHE = {}
def build_prefix_user_indices(cascade: torch.Tensor) -> torch.Tensor:
    if cascade.dim() != 2:
        raise ValueError(f"build_prefix_user_indices expects 2D tensor, got {cascade.shape}")

    B, L = cascade.size()
    device = cascade.device

    key = (L, device.type, device.index)
    tril = _TRIL_CACHE.get(key)
    if tril is None or tril.device != device:
        tril = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=0)
        _TRIL_CACHE[key] = tril

    seq_expanded = cascade.unsqueeze(1).expand(-1, L, -1)
    prev_users = seq_expanded.masked_fill(~tril.unsqueeze(0), -1)
    return prev_users.view(B * L, L).long()



def online_history_random_mask(
    selected_embed: torch.Tensor,   
    cas_mask: torch.Tensor,        
    p: float = 0.15,
    min_length: int = 10,           
):
    if (p is None) or (p <= 0):
        return selected_embed, cas_mask

    B, L, D = selected_embed.shape
    device = selected_embed.device
    valid = ~cas_mask 

    lengths = valid.long().sum(dim=1)
    should_aug = (lengths > min_length).unsqueeze(1) 

    rand = torch.rand((B, L), device=device)
    drop = (rand < p) & valid & should_aug

    drop[:, 0] = False
    embed_aug = selected_embed.masked_fill(drop.unsqueeze(-1), 0.0)
    mask_aug = cas_mask | drop

    return embed_aug, mask_aug
