"""Modelos con el vector de features: MLP (propuesta 1) y GRU + features en la cabeza (propuesta 2).
TimesFM con features en la cabeza irá aquí."""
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


def patchify(x: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, C, T) -> (B, T/patch, C·patch): cada paso de la GRU recibe `patch` muestras seguidas de cada canal
    (primero las del canal 0, luego las del canal 1)."""
    b, c, t = x.shape
    assert t % patch == 0, f"T={t} no es múltiplo del parche {patch}"
    return x.reshape(b, c, t // patch, patch).permute(0, 2, 1, 3).reshape(b, t // patch, c * patch)


class GRUFeatures(nn.Module):
    """Propuesta 2: señal (PPG, ECG) -> parches -> GRU -> h_T, concatenado con las features -> cabeza -> (PAS, PAD).

    - Patching: ventanas de `patch` muestras (25 = 0.2 s a 125 Hz): la GRU ve 150 pasos en vez de 3750.
    - `use_features=False` da la variante de solo señal (ablación): ignora el segundo argumento.
    - Cabeza: bloques Linear(bias=False) -> BatchNorm1d -> ReLU -> [Dropout] y Linear final en 0 (predice la media de
      train al empezar, MSE ≈ 1). Dropout también entre las capas de la GRU (nn.GRU solo lo aplica entre capas).
    - La GRU usa la inicialización por defecto de PyTorch.
    - `bottleneck` (opcional): Linear(hidden -> bottleneck) sobre h_T antes de unirlo con las features, para limitar
      cuánta información de la señal llega a la cabeza (prueba contra memorizar pacientes). None = sin cuello (los
      modelos guardados antes cargan igual).
    """

    def __init__(self, n_channels: int = 2, n_feat: int = 5, patch: int = 25, hidden: int = 64, layers: int = 2,
                 head=(64,), dropout: float = 0.0, use_features: bool = True, n_out: int = 2,
                 bottleneck: int | None = None):
        super().__init__()
        self.patch, self.use_features = patch, use_features
        self.gru = nn.GRU(n_channels * patch, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.bottleneck = nn.Linear(hidden, bottleneck) if bottleneck else None
        layers_head, d = [], (bottleneck or hidden) + (n_feat if use_features else 0)
        for h in head:
            layers_head += [nn.Linear(d, h, bias=False), nn.BatchNorm1d(h), nn.ReLU()]
            if dropout > 0:
                layers_head.append(nn.Dropout(dropout))
            d = h
        self.body = nn.Sequential(*layers_head)
        self.head = nn.Linear(d, n_out)
        for m in self.body:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        _zero_head(self.head)

    def encode(self, x_sig: torch.Tensor) -> torch.Tensor:
        """(B, C, T) -> h_T de la última capa, (B, hidden); con cuello, (B, bottleneck)."""
        _, h = self.gru(patchify(x_sig, self.patch))
        return h[-1] if self.bottleneck is None else self.bottleneck(h[-1])

    def forward(self, x_sig: torch.Tensor, x_feat: torch.Tensor | None = None) -> torch.Tensor:
        z = self.encode(x_sig)
        if self.use_features:
            z = torch.cat([z, x_feat], dim=1)
        return self.head(self.body(z))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
