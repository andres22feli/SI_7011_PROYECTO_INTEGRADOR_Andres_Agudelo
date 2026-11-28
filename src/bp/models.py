"""Modelos con el vector de features. Por ahora: MLP (propuesta 1). La GRU y TimesFM con features en la cabeza irán aquí."""
import torch
import torch.nn as nn


def _zero_head(layer: nn.Linear) -> None:
    """Última capa en 0: la red empieza prediciendo 0 en escala normalizada = la media de train (como Avg. Guessing),
    así que la pérdida MSE inicial es ≈ 1."""
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class MLPFeatures(nn.Module):
    """Bloques Linear(bias=False) -> BatchNorm1d -> ReLU -> [Dropout], y una cabeza Linear -> (PAS, PAD) normalizadas.

    Inicialización He (Kaiming) para las capas ocultas, pensada para ReLU; la cabeza empieza en 0.
    """

    def __init__(self, n_in: int = 5, hidden=(64, 32), dropout: float = 0.0, n_out: int = 2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h, bias=False), nn.BatchNorm1d(h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_out)
        for m in self.body:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        _zero_head(self.head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
