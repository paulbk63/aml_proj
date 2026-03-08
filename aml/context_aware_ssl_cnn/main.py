# ============================================================
# Context-Aware Self-Supervised Learning with GNN
# Fully Runnable Reference Implementation
# ============================================================

import sys
import subprocess

# ------------------------------------------------------------
# STEP 1: Auto-install required packages (safe & minimal)
# ------------------------------------------------------------
def ensure_packages():
    required = [
        "torch",
        "torchvision",
        "torch-geometric",
        "numpy"
    ]
    for pkg in required:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", pkg]
            )

ensure_packages()

# ------------------------------------------------------------
# STEP 2: Imports
# ------------------------------------------------------------
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool

# ------------------------------------------------------------
# STEP 3: Configuration
# ------------------------------------------------------------
IMAGE_SIZE = 64
PATCH_SIZE = 16
NUM_CLASSES = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------
# STEP 4: Dataset Download (CIFAR-10)
# ------------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

train_dataset = datasets.CIFAR10(
    root="data/raw/cifar10",
    train=True,
    download=True,
    transform=transform
)

image, label = train_dataset[0]
image = image.to(DEVICE)

print("[INFO] CIFAR-10 loaded successfully")

# ------------------------------------------------------------
# STEP 5: Patch Extraction
# ------------------------------------------------------------
def extract_patches(img, patch_size):
    patches = []
    _, H, W = img.shape
    for i in range(0, H, patch_size):
        for j in range(0, W, patch_size):
            patch = img[:, i:i+patch_size, j:j+patch_size]
            patches.append(patch)
    return torch.stack(patches)

patches = extract_patches(image, PATCH_SIZE).to(DEVICE)
num_patches = patches.shape[0]

print(f"[INFO] Extracted {num_patches} patches")

# ------------------------------------------------------------
# STEP 6: Self-Supervised Encoder (Feature Extractor)
# ------------------------------------------------------------
class SSL_Encoder(torch.nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, stride=2),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, stride=2),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1)
        )
        self.fc = torch.nn.Linear(64, out_dim)

    def forward(self, x):
        x = self.net(x).squeeze()
        x = self.fc(x)
        return F.normalize(x, dim=1)

encoder = SSL_Encoder().to(DEVICE)
encoder.eval()

with torch.no_grad():
    features = encoder(patches)

print("[INFO] Patch features extracted")

# ------------------------------------------------------------
# STEP 7: Graph Construction (Grid-Based)
# ------------------------------------------------------------
edge_list = []

grid_size = int((IMAGE_SIZE / PATCH_SIZE))

for i in range(num_patches):
    if (i + 1) % grid_size != 0:
        edge_list.append([i, i + 1])
        edge_list.append([i + 1, i])
    if i + grid_size < num_patches:
        edge_list.append([i, i + grid_size])
        edge_list.append([i + grid_size, i])

edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous().to(DEVICE)
batch = torch.zeros(num_patches, dtype=torch.long).to(DEVICE)

print("[INFO] Graph constructed")

# ------------------------------------------------------------
# STEP 8: Graph Neural Network
# ------------------------------------------------------------
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.fc = torch.nn.Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.fc(x)

model = GCN(
    in_channels=features.shape[1],
    hidden_channels=64,
    num_classes=NUM_CLASSES
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ------------------------------------------------------------
# STEP 9: Training (Single-Image Demonstration)
# ------------------------------------------------------------
graph_data = Data(
    x=features,
    edge_index=edge_index,
    y=torch.tensor([label]).to(DEVICE),
    batch=batch
)

model.train()
for epoch in range(10):
    optimizer.zero_grad()
    output = model(
        graph_data.x,
        graph_data.edge_index,
        graph_data.batch
    )
    loss = F.cross_entropy(output, graph_data.y)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

# ------------------------------------------------------------
# STEP 10: Evaluation
# ------------------------------------------------------------
model.eval()
prediction = output.argmax(dim=1).item()

print("\n========== RESULT ==========")
print(f"True Label     : {label}")
print(f"Predicted     : {prediction}")
print("============================")
