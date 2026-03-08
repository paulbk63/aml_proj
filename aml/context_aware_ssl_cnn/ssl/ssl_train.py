import torch
import torch.nn.functional as F

def contrastive_loss(z1, z2, temperature=0.5):
    sim = torch.cosine_similarity(z1, z2)
    loss = -sim.mean() / temperature
    return loss

def train_ssl(model, dataloader, optimizer, epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for x1, x2 in dataloader:
            z1 = model(x1)
            z2 = model(x2)
            loss = contrastive_loss(z1, z2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"SSL Epoch {epoch+1}, Loss: {total_loss:.4f}")
