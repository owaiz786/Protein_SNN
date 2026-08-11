import torch
from torch import nn

try:
    from norse.torch.module.lif import LIFRecurrent, LIFParameters
    from norse.torch.module.leaky_integrator import LILinearCell
except ImportError as exc:
    raise ImportError("Norse LIF modules not found.") from exc

from config import HIDDEN_SIZE_1, HIDDEN_SIZE_2, DROPOUT_RATE


def _unpack(x):
    if isinstance(x, (tuple, list)):
        return x[0]
    return x


class InputProjection(nn.Module):
    """Linear projection layer to increase input dimensionality."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.ReLU()
        
    def forward(self, x):
        # x: (time, batch, input_dim)
        x = self.proj(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class SNN(nn.Module):
    """
    Enhanced SNN with:
    1. Input projection layer
    2. Two LIF recurrent layers
    3. MLP readout instead of simple linear
    4. Proper dropout and regularization
    """

    def __init__(
        self,
        input_dim: int,
        hidden1: int = HIDDEN_SIZE_1,
        hidden2: int = HIDDEN_SIZE_2,
        n_classes: int = 3,
        tau_mem: float = 20e-3,
        tau_syn: float = 5e-3,
        dropout: float = DROPOUT_RATE
    ):
        super().__init__()

        # Input projection
        self.input_proj = InputProjection(input_dim, hidden_dim=64)

        lif_params = LIFParameters(
            tau_mem_inv=torch.as_tensor(1.0 / tau_mem),
            tau_syn_inv=torch.as_tensor(1.0 / tau_syn),
            v_leak=torch.as_tensor(0.0),
            v_th=torch.as_tensor(0.5),
            v_reset=torch.as_tensor(0.0),
            method="super",
            alpha=torch.as_tensor(100.0)
        )

        self.lif1 = LIFRecurrent(64, hidden1, p=lif_params)
        self.drop1 = nn.Dropout(dropout)
        self.lif2 = LIFRecurrent(hidden1, hidden2, p=lif_params)
        self.drop2 = nn.Dropout(dropout)
        
        # MLP readout instead of simple linear
        self.readout = nn.Sequential(
            nn.Linear(hidden2, 64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (time, batch, input_dim)
        
        # Input projection
        x = self.input_proj(x)
        
        # LIF layers
        spikes1 = self.drop1(_unpack(self.lif1(x)))
        spikes2 = self.drop2(_unpack(self.lif2(spikes1)))
        
        # Readout: mean pooling over time
        # spikes2: (time, batch, hidden2)
        pooled = spikes2.mean(dim=0)  # (batch, hidden2)
        logits = self.readout(pooled)
        
        return logits


class EnsembleSNN(nn.Module):
    """
    Ensemble of multiple SNN models with different initializations.
    """
    
    def __init__(
        self,
        input_dim: int,
        n_models: int = 5,
        hidden1: int = HIDDEN_SIZE_1,
        hidden2: int = HIDDEN_SIZE_2,
        n_classes: int = 3
    ):
        super().__init__()
        
        self.models = nn.ModuleList([
            SNN(input_dim, hidden1, hidden2, n_classes)
            for _ in range(n_models)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Average predictions from all models
        outputs = [model(x) for model in self.models]
        return torch.stack(outputs).mean(dim=0)