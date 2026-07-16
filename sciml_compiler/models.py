import torch
import torch.nn as nn

class BaselineMLP(nn.Module):
    """Standard Multilayer Perceptron (MLP) for coordinate-to-field mapping."""
    def __init__(self, input_dim: int = 2, hidden_dims: list = [64, 64, 64], output_dim: int = 1):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.Tanh())  # Tanh activation function is standard for SciML
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            coords: Tensor of shape (num_points, input_dim) representing (x, t) coordinates.
            
        Returns:
            Tensor of shape (num_points, output_dim) representing the field values.
        """
        return self.net(coords)


class TheoryConstrainedMLP(nn.Module):
    """Wrapper that applies the PhysicalProjectionLayer to the baseline MLP's output on a grid."""
    def __init__(self, baseline_mlp: nn.Module, projection_layer: nn.Module, grid_coords_np: torch.Tensor):
        super().__init__()
        self.baseline_mlp = baseline_mlp
        self.projection_layer = projection_layer
        
        # Store grid coordinates as a buffer
        grid_coords_torch = torch.tensor(grid_coords_np, dtype=torch.float32)
        self.register_buffer('grid_coords', grid_coords_torch)

    def forward(self) -> torch.Tensor:
        """Evaluates the baseline MLP on the grid and projects outputs onto the physical subspace.
        
        Returns:
            Tensor of shape (N,) containing the constrained field values on the grid.
        """
        # y_raw shape: (N, 1)
        y_raw = self.baseline_mlp(self.grid_coords)
        
        # Squeeze to (N,)
        y_raw = y_raw.squeeze(-1)
        
        # Reshape to (1, N) for the batch-dimension of projection_layer
        y_raw_batched = y_raw.unsqueeze(0)
        
        # Project
        y_constrained_batched = self.projection_layer(y_raw_batched)
        
        # Return squeezed (N,)
        return y_constrained_batched.squeeze(0)

    def predict_unconstrained(self) -> torch.Tensor:
        """Returns the unconstrained raw output of the baseline MLP on the grid."""
        with torch.no_grad():
            y_raw = self.baseline_mlp(self.grid_coords)
            return y_raw.squeeze(-1)
