import torch
import torch.nn as nn
import numpy as np

def compute_pinv_svd(A: torch.Tensor, rtol: float = 1e-6) -> torch.Tensor:
    """Computes the Moore-Penrose pseudo-inverse of A using Singular Value Decomposition (SVD)."""
    # A is of shape (M, N)
    # Perform SVD: A = U * S * V^T (U is M x K, S is K, Vh is K x N)
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    
    # Threshold singular values
    max_S = torch.max(S)
    threshold = rtol * max_S
    
    # Invert non-zero singular values
    S_inv = torch.zeros_like(S)
    mask = S > threshold
    S_inv[mask] = 1.0 / S[mask]
    
    # A_pinv = V * S_inv * U^T = Vh^T * diag(S_inv) * U^T
    # Vh.t() has shape (N, K), S_inv.unsqueeze(0) is (1, K), U.t() is (K, M)
    A_pinv = torch.matmul(Vh.t() * S_inv.unsqueeze(0), U.t())
    return A_pinv


class PhysicalProjectionLayer(nn.Module):
    """A PyTorch layer that projects raw neural network outputs into the physical constraint subspace."""
    def __init__(self, A_np: np.ndarray, b_np: np.ndarray, rtol: float = 1e-6):
        super().__init__()
        # Convert constraint matrix and vector to torch tensors
        A_torch = torch.tensor(A_np, dtype=torch.float32)
        b_torch = torch.tensor(b_np, dtype=torch.float32)

        # Compute pseudo-inverse via SVD
        A_pinv_torch = compute_pinv_svd(A_torch, rtol=rtol)

        # Register matrices as buffers to handle GPU mapping and save states
        self.register_buffer('A', A_torch)
        self.register_buffer('b', b_torch)
        self.register_buffer('A_pinv', A_pinv_torch)

        # Print check of projection accuracy
        # Verify A * A_pinv * b = b (consistency check)
        check_b = torch.matmul(self.A, torch.matmul(self.A_pinv, self.b))
        residual = torch.norm(check_b - self.b)
        print(f"[Synthesizer] SVD compilation finished. Consistency residual: {residual.item():.2e}")

    def forward(self, y_raw: torch.Tensor) -> torch.Tensor:
        """Projects the unconstrained model output y_raw to satisfy A * y = b.
        
        Args:
            y_raw: Tensor of shape (batch_size, N) where N is the grid size.
            
        Returns:
            y_constrained: Tensor of shape (batch_size, N) satisfying A * y_constrained = b.
        """
        # Residual of raw output: R = A * y_raw^T - b
        # Vectorized for batch dimension: residual shape is (batch_size, M)
        residual = torch.matmul(y_raw, self.A.t()) - self.b.unsqueeze(0)
        
        # Correction term: C = A_pinv * residual
        # Vectorized: correction shape is (batch_size, N)
        correction = torch.matmul(residual, self.A_pinv.t())
        
        # Constrained output
        y_constrained = y_raw - correction
        return y_constrained
