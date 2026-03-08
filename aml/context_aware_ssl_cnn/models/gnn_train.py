import torch
import torch.nn.functional as F

def train_gnn(model, data_loader, optimizer, epochs=20):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for data in data_loader:
            optimizer.zero_grad()
            out = model(data.x, data.edge_index, data.batch)
            loss = F.cross_entropy(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"GNN Epoch {epoch+1}, Loss: {total_loss:.4f}")
