from sklearn.metrics import accuracy_score

def evaluate(model, data_loader):
    model.eval()
    y_true, y_pred = [], []

    for data in data_loader:
        out = model(data.x, data.edge_index, data.batch)
        pred = out.argmax(dim=1)
        y_true.extend(data.y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())

    return accuracy_score(y_true, y_pred)
