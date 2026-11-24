import torch

def triplets_custom(edge_index, num_nodes):
    row, col = edge_index  # j->i

    e_idx = torch.arange(row.size(0), device=row.device)
    
    sort_idx = torch.argsort(col)
    sorted_e1 = e_idx[sort_idx]
    
    node_counts = torch.bincount(col, minlength=num_nodes)
    
    node_ptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=row.device)
    node_ptr[1:] = torch.cumsum(node_counts, dim=0)
    
    j_nodes = row
    num_triplets = node_counts[j_nodes]
    
    idx_i = col.repeat_interleave(num_triplets)
    idx_j = row.repeat_interleave(num_triplets)
    
    starts = node_ptr[j_nodes]
    total_triplets = num_triplets.sum().item()
    
    if total_triplets > 0:
        valid_e2 = num_triplets > 0
        num_triplets_v = num_triplets[valid_e2]
        starts_v = starts[valid_e2]
        
        base = starts_v.repeat_interleave(num_triplets_v)
        
        global_arange = torch.arange(total_triplets, device=row.device)
        group_starts = torch.zeros(len(num_triplets_v), dtype=torch.long, device=row.device)
        if len(num_triplets_v) > 1:
            group_starts[1:] = torch.cumsum(num_triplets_v, dim=0)[:-1]
        
        local_offsets = global_arange - group_starts.repeat_interleave(num_triplets_v)
        read_idx = base + local_offsets
        
        idx_kj = sorted_e1[read_idx]
        idx_k = row[idx_kj]
        
        e2_idx = torch.arange(len(row), device=row.device).repeat_interleave(num_triplets)
        
        mask = idx_i != idx_k
        idx_i, idx_j, idx_k = idx_i[mask], idx_j[mask], idx_k[mask]
        idx_ji = e2_idx[mask]
        idx_kj = idx_kj[mask]
    else:
        idx_i = torch.empty(0, dtype=torch.long, device=row.device)
        idx_j = torch.empty(0, dtype=torch.long, device=row.device)
        idx_k = torch.empty(0, dtype=torch.long, device=row.device)
        idx_kj = torch.empty(0, dtype=torch.long, device=row.device)
        idx_ji = torch.empty(0, dtype=torch.long, device=row.device)

    return idx_i, idx_j, idx_k, idx_kj, idx_ji

# Simple graph
# 0 -> 1, 1 -> 2, 2 -> 0, 1 -> 0
edge_index = torch.tensor([
    [0, 1, 2, 1],
    [1, 2, 0, 0]
])
num_nodes = 3
i, j, k, kj, ji = triplets_custom(edge_index, num_nodes)
print("i:", i.tolist())
print("j:", j.tolist())
print("k:", k.tolist())
print("kj (e1):", kj.tolist())
print("ji (e2):", ji.tolist())
