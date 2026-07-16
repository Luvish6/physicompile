import numpy as np

def generate_continuity_dataset(Nx: int = 20, Nt: int = 20, num_train_points: int = 50, noise_std: float = 0.0, random_seed: int = 42):
    """Generates the coordinate grid and analytical solution for the 1D continuity/advection equation,
    and samples a scarce training subset.
    
    Equation: d(rho)/dt + v_0 * d(rho)/dx = 0
    Domain: x in [0, 1], t in [0, 1]
    Initial condition: rho(x, 0) = sin(2 * pi * x)
    Analytical solution: rho(x, t) = sin(2 * pi * (x - v_0 * t))
    """
    np.random.seed(random_seed)
    v_0 = 1.0

    # Grid coordinates
    x_grid = np.linspace(0.0, 1.0, Nx)
    t_grid = np.linspace(0.0, 1.0, Nt)

    # 2D Meshgrid
    X, T = np.meshgrid(x_grid, t_grid, indexing='ij')
    X_flat = X.flatten()
    T_flat = T.flatten()
    N = Nx * Nt

    # Full grid coordinates: shape (N, 2)
    val_coords = np.stack([X_flat, T_flat], axis=1)

    # Exact solution: shape (N,)
    # Under periodic boundary conditions and traveling wave
    val_vals = np.sin(2 * np.pi * (X_flat - v_0 * T_flat))

    # Scarce training set selection
    train_indices = np.random.choice(N, size=num_train_points, replace=False)
    train_coords = val_coords[train_indices]
    
    # Add noise if specified
    noise = np.random.normal(0, noise_std, size=num_train_points) if noise_std > 0 else 0
    train_vals = val_vals[train_indices] + noise

    return {
        "x_grid": x_grid,
        "t_grid": t_grid,
        "train_coords": train_coords,
        "train_vals": train_vals,
        "val_coords": val_coords,
        "val_vals": val_vals,
        "train_indices": train_indices
    }
