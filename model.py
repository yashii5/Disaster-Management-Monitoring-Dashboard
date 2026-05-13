
import torch
import torch.nn as nn
import torch.nn.functional as F

class ModalityProjector(nn.Module):
    def __init__(self, in_dim, proj_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, proj_dim)
    def forward(self, x):
        return self.fc(x)

class SimpleTransformerEncoder(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=4, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.d_model = d_model
    def forward(self, x, src_key_padding_mask=None):
        return self.transformer(x, src_key_padding_mask=src_key_padding_mask)

class TMDM(nn.Module):
    def __init__(self, config):
        super().__init__()
        d_model = config.get('d_model', 256)
        self.static_proj = ModalityProjector(config['static_dim'], d_model)
        self.supply_proj = ModalityProjector(config['supply_dim'], d_model)
        self.weather_proj = ModalityProjector(config['weather_dim'], d_model)
        self.other_proj = ModalityProjector(config['other_dim'], d_model)
        self.transformer = SimpleTransformerEncoder(d_model=d_model,
                                                    nhead=config.get('nhead',8),
                                                    num_layers=config.get('num_layers',4),
                                                    dim_feedforward=config.get('ff_dim',1024),
                                                    dropout=config.get('dropout',0.1))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.head_prob = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.GELU(),
            nn.Linear(d_model//2, 1)
        )
        self.head_supply = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.GELU(),
            nn.Linear(d_model//2, 1)
        )
        self.head_alloc = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.GELU(),
            nn.Linear(d_model//2, config['alloc_out_dim'])
        )

    def forward(self, static_x, weather_x_seq, supply_x, other_x=None):
        B = static_x.size(0)
        tokens = []
        cls_tok = self.cls_token.expand(-1, B, -1)
        tokens.append(cls_tok)
        st = self.static_proj(static_x).unsqueeze(0)
        tokens.append(st)
        sv = self.supply_proj(supply_x).unsqueeze(0)
        tokens.append(sv)
        T = weather_x_seq.size(1)
        wproj = self.weather_proj(weather_x_seq.view(-1, weather_x_seq.size(-1)))
        wproj = wproj.view(B, T, -1).permute(1,0,2)
        tokens.append(wproj)
        if other_x is not None:
            ot = self.other_proj(other_x).unsqueeze(0)
            tokens.append(ot)
        seq = torch.cat(tokens, dim=0)
        out = self.transformer(seq)
        cls_out = out[0]
        prob_logits = self.head_prob(cls_out).squeeze(-1)
        supply_pred = self.head_supply(cls_out).squeeze(-1)
        alloc_scores = self.head_alloc(cls_out)
        return prob_logits, supply_pred, alloc_scores
