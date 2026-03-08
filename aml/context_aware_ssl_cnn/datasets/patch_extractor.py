import torch

def extract_patches(image, patch_size=16):
    patches = []
    _, H, W = image.shape

    for i in range(0, H, patch_size):
        for j in range(0, W, patch_size):
            patch = image[:, i:i+patch_size, j:j+patch_size]
            patches.append(patch)

    return patches
