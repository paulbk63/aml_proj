import torch

def build_grid_graph(num_patches, grid_size):
    edge_index = []

    for i in range(num_patches):
        if i + 1 < num_patches:
            edge_index.append([i, i + 1])
            edge_index.append([i + 1, i])

    return torch.tensor(edge_index).t().contiguous()
