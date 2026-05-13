
import numpy as np
import torch
from torch.utils.data import Dataset

class SyntheticDisasterDataset(Dataset):
    '''
    Creates synthetic data for zones.
    Each sample:
      - static: vector (static_dim)
      - weather: sequence (T, weather_dim)
      - supply: vector (supply_dim)
      - y_prob: 0/1 label
      - y_supply: float [0,1]
      - alloc_target: vector (alloc_out_dim) optional
    '''
    def __init__(self, n_samples=2000, static_dim=16, weather_dim=8, supply_dim=10, T=6, alloc_out_dim=3, seed=42):
        np.random.seed(seed)
        self.N = n_samples
        self.static_dim = static_dim
        self.weather_dim = weather_dim
        self.supply_dim = supply_dim
        self.T = T
        self.alloc_out_dim = alloc_out_dim
        # generate
        self.static = np.random.randn(n_samples, static_dim).astype('float32')
        self.weather = np.random.randn(n_samples, T, weather_dim).astype('float32')
        # introduce occasional extreme weather
        for i in range(n_samples//10):
            idx = np.random.randint(0, n_samples)
            t = np.random.randint(0, T)
            self.weather[idx, t] += np.random.randn(weather_dim).astype('float32')*6.0
        self.supply = np.clip(np.abs(np.random.randn(n_samples, supply_dim).astype('float32')*5.0 + 20.0), 0, 1000)
        # labels: if recent rainfall (weather[:, -1, 0]) high and supply low -> disaster_prob 1
        rain_signal = self.weather[:, -1, 0]
        supply_sum = self.supply.sum(axis=1)
        prob_raw = (rain_signal > 1.5).astype(float) * (supply_sum < 200).astype(float)
        # add noise
        prob_raw = np.clip(prob_raw + 0.1*np.random.randn(n_samples), 0, 1)
        self.y_prob = (prob_raw > 0.5).astype('float32')
        # supply adequacy: normalized inverse of shortage
        self.y_supply = np.clip(supply_sum / (50 + 0.5*np.abs(self.static.sum(axis=1)) ), 0, 1).astype('float32')
        # allocation target: simple normalized shortage per resource
        shortage = np.maximum(0, 100 - self.supply)  # pretend each resource desired=100
        self.alloc_target = (shortage / (shortage.sum(axis=1, keepdims=True)+1e-6)).astype('float32')
    def __len__(self):
        return self.N
    def __getitem__(self, idx):
        return {
            'static': torch.from_numpy(self.static[idx]),
            'weather': torch.from_numpy(self.weather[idx]),
            'supply': torch.from_numpy(self.supply[idx]),
            'y_prob': torch.tensor(self.y_prob[idx]),
            'y_supply': torch.tensor(self.y_supply[idx]),
            'alloc_target': torch.from_numpy(self.alloc_target[idx])
        }
