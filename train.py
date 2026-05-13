
import torch
from torch.utils.data import DataLoader, random_split
from data_simulator import SyntheticDisasterDataset
from model import TMDM
import os

def train_and_save(model_path='/mnt/data/TMDM_Project/checkpoints/tmdm.pth', epochs=6, batch_size=64):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    config = {
        'd_model': 128,
        'static_dim': 16,
        'weather_dim': 8,
        'supply_dim': 10,
        'other_dim': 4,
        'nhead': 4,
        'num_layers': 3,
        'ff_dim': 512,
        'alloc_out_dim': 10
    }
    ds = SyntheticDisasterDataset(n_samples=2000, static_dim=config['static_dim'],
                                 weather_dim=config['weather_dim'], supply_dim=config['supply_dim'],
                                 T=6, alloc_out_dim=config['alloc_out_dim'])
    n_val = int(0.15 * len(ds))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TMDM(config).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    bce_loss = torch.nn.BCEWithLogitsLoss()
    mse_loss = torch.nn.MSELoss()
    best_val = 1e9
    for epoch in range(1, epochs+1):
        model.train()
        running = 0.0
        for batch in train_loader:
            static = batch['static'].to(device)
            weather = batch['weather'].to(device)
            supply = batch['supply'].to(device)
            y_prob = batch['y_prob'].float().to(device)
            y_supply = batch['y_supply'].float().to(device)
            alloc_target = batch['alloc_target'].to(device)
            logits, supply_pred, alloc_scores = model(static, weather, supply)
            loss_a = bce_loss(logits, y_prob)
            loss_b = mse_loss(torch.sigmoid(supply_pred), y_supply)
            loss_c = mse_loss(torch.softmax(alloc_scores, dim=1), alloc_target)
            loss = loss_a + loss_b + 0.1*loss_c
            optim.zero_grad()
            loss.backward()
            optim.step()
            running += loss.item()
        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                static = batch['static'].to(device)
                weather = batch['weather'].to(device)
                supply = batch['supply'].to(device)
                y_prob = batch['y_prob'].float().to(device)
                y_supply = batch['y_supply'].float().to(device)
                alloc_target = batch['alloc_target'].to(device)
                logits, supply_pred, alloc_scores = model(static, weather, supply)
                loss_a = bce_loss(logits, y_prob)
                loss_b = mse_loss(torch.sigmoid(supply_pred), y_supply)
                loss_c = mse_loss(torch.softmax(alloc_scores, dim=1), alloc_target)
                val_loss += (loss_a + loss_b + 0.1*loss_c).item()
        val_loss /= len(val_loader)
        print(f"Epoch {epoch} train_loss {running/len(train_loader):.4f} val_loss {val_loss:.4f}")
        # save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save({'model_state': model.state_dict(), 'config': config}, model_path)
    print('Training complete. Model saved to', model_path)

if __name__ == '__main__':
    train_and_save()
