
# TMDM - Transformer Multi-Task Disaster Manager (Demo)

This project is a demo implementation of the TMDM architecture:
- Transformer-based shared encoder
- Multi-task heads: disaster probability, supply adequacy, allocation scores

Included:
- model.py : PyTorch model
- data_simulator.py : synthetic dataset generator
- train.py : training script (saves model to checkpoints/)
- api.py : FastAPI server with /predict
- frontend_index.html : simple Leaflet demo that calls /predict
- requirements.txt

How to run:
1. Install dependencies (`pip install -r requirements.txt`)
2. Train: `python train.py` (saves model to checkpoints/)
3. Run API: `python api.py` (or `uvicorn api:app --reload`)
4. Serve frontend: open frontend_index.html in a browser that proxies to the API
   (for local testing, place it in the same folder served by a static server)

Notes:
- The dataset is synthetic for demonstration. Replace with real features for production.
- Allocation head outputs scores per resource; post-process to form transfers (LP/greedy).
