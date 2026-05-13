
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import uvicorn
from model import TMDM
import numpy as np

app = FastAPI(title='TMDM Demo API')

class PredictRequest(BaseModel):
    static: list
    weather: list  # list of timesteps, each is list
    supply: list

# load model if exists
MODEL_PATH = '/mnt/data/TMDM_Project/checkpoints/tmdm.pth'
model = None
device = torch.device('cpu')
if __name__ != '__main__':
    try:
        ck = torch.load(MODEL_PATH, map_location=device)
        cfg = ck['config']
        model = TMDM(cfg)
        model.load_state_dict(ck['model_state'])
        model.eval()
    except Exception as e:
        model = None

@app.post('/predict')
def predict(req: PredictRequest):
    # convert inputs
    static = torch.tensor(req.static, dtype=torch.float32).unsqueeze(0)
    weather = torch.tensor(req.weather, dtype=torch.float32).unsqueeze(0)
    supply = torch.tensor(req.supply, dtype=torch.float32).unsqueeze(0)
    if model is None:
        # fallback heuristic
        rain = float(weather[0, -1, 0].item())
        supply_sum = float(supply.sum().item())
        prob = float((rain > 1.5 and supply_sum < 200))
        supply_score = float(min(1.0, supply_sum / 200.0))
        alloc = [float(x) for x in (supply / (supply.sum()+1e-6)).squeeze(0).numpy().tolist()]
        return {'prob': prob, 'supply_score': supply_score, 'alloc_scores': alloc, 'note': 'heuristic fallback (model not loaded)'}
    else:
        with torch.no_grad():
            logits, supply_pred, alloc_scores = model(static, weather, supply)
            prob = float(torch.sigmoid(logits).item())
            supply_score = float(torch.sigmoid(supply_pred).item())
            alloc = torch.softmax(alloc_scores, dim=1).squeeze(0).tolist()
            return {'prob': prob, 'supply_score': supply_score, 'alloc_scores': alloc}

@app.get('/')
def root():
    return {'status': 'TMDM API running. POST /predict with static, weather, supply.'}

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
