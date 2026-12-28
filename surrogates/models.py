"""Paper architectures; parameter names also load the original checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv, global_mean_pool
from torch_geometric.nn.models import MLP


class LinearMLP(nn.Module):
    """The paper GINE uses a single linear map, with normalization outside it."""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_channels = in_features
        self.layers = nn.ModuleList([nn.Linear(in_features, out_features)])

    def forward(self, x):
        return self.layers[0](x)


class MLPBasic(nn.Module):
    def __init__(self, input_dim, target, hours=24):
        super().__init__()
        self.heads = nn.ModuleDict({target: MLP(
            in_channels=input_dim, hidden_channels=128, out_channels=hours,
            num_layers=3, dropout=.3)})

    def forward(self, x, edge_index, edge_attr, batch=None):
        return {k: torch.where(x[:, :1] != 0, F.softplus(head(x)), 0.)
                for k, head in self.heads.items()}


class GNNOnly(nn.Module):
    def __init__(self, input_dim, target, hours=24):
        super().__init__()
        self.input_fc = nn.Linear(input_dim, 128)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for width in (128, 64):
            self.layers.append(GINEConv(LinearMLP(width, 64), edge_dim=3, train_eps=True))
            self.norms.append(nn.LayerNorm(64))
        self.mlp_read = LinearMLP(64, 64)
        self.dropout = nn.Dropout(.3)
        self.heads = nn.ModuleDict({target: LinearMLP(64 + 64 + 128, hours)})

    def forward(self, x, edge_index, edge_attr, batch=None):
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        h0 = F.relu(self.input_fc(x))
        h = h0
        for conv, norm in zip(self.layers, self.norms):
            h = F.relu(norm(conv(h, edge_index, edge_attr)))
        context = self.mlp_read(global_mean_pool(h, batch))[batch]
        h = self.dropout(torch.cat((h, context, h0), dim=-1))
        return {k: torch.where(x[:, :1] != 0, F.softplus(head(h)), 0.)
                for k, head in self.heads.items()}


def build_model(name, input_dim, target, hours=24, device="cpu"):
    classes = {"MLPBasic": MLPBasic, "GNNOnly": GNNOnly}
    return classes[name](input_dim, target, hours).to(device)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["cfg"]
    if cfg["mlp_layers"] != (3 if cfg["model_type"] == "MLPBasic" else 1):
        raise ValueError("Checkpoint architecture is outside the paper subset")
    model = build_model(cfg["model_type"], checkpoint["input_dim"], cfg["target_key"], cfg["seq_len"], device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()
