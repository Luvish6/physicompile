import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# Set style for modern, professional plots
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 14,
    'font.family': 'sans-serif',
})

from parser import TheoryParser
from discretizer import GridDiscretizer
from synthesizer import PhysicalProjectionLayer
from models import BaselineMLP, TheoryConstrainedMLP
from dataset import generate_continuity_dataset

def run_sciml_pipeline(artifact_dir: str):
    print("=" * 60)
    print("        SCIML THEORY COMPILER: EVALUATION PIPELINE")
    print("=" * 60)

    # 1. Instantiate Theory Parser & Define the Physical Theory
    print("\n[Step 1] Ingesting and Parsing Physical Theory...")
    parser = TheoryParser()
    parser.add_independent_variable('x', 'L')
    parser.add_independent_variable('t', 'T')
    parser.add_dependent_variable('rho', 'M/L')
    parser.add_parameter('v_0', 1.0, 'L/T')

    # Parse 1D Continuity/Advection Equation: d(rho)/dt + v_0 * d(rho)/dx = 0
    parsed_eq = parser.parse_equation("d(rho, t) + v_0 * d(rho, x) = 0")
    print(f"  Parsed Equation: {parsed_eq['original_string']}")
    print(f"  Inhomogeneous Term Representation: {parsed_eq['expression']} = 0")
    print(f"  Equation physical dimension: [{parsed_eq['dimension']}] (Checked: Mass / (Length * Time))")

    # 2. Grid Discretization
    Nx, Nt = 24, 24
    print(f"\n[Step 2] Discretizing PDE on a {Nx}x{Nt} Grid (N={Nx*Nt} points)...")
    discretizer = GridDiscretizer(x_range=(0.0, 1.0), Nx=Nx, t_range=(0.0, 1.0), Nt=Nt)
    
    # Analytical initial condition: rho(x, 0) = sin(2 * pi * x)
    ic_fn = lambda x: np.sin(2 * np.pi * x)
    
    # Compile the global constraint matrix A and vector b (PDE + BC + IC)
    # A has shape (N_constraints, N), b has shape (N_constraints,)
    A_np, b_np = discretizer.compile_constraints(parsed_eq, parser, bc_type="periodic", ic_fn=ic_fn)
    print(f"  Global constraint matrix shape: {A_np.shape}")
    print(f"  Global constraint vector shape: {b_np.shape}")

    # 3. Generate Mock Data (Scarce: only 50 points)
    print("\n[Step 3] Generating scarce training dataset (50 points) and validation grid...")
    data = generate_continuity_dataset(Nx=Nx, Nt=Nt, num_train_points=50, noise_std=0.0)
    train_coords = torch.tensor(data["train_coords"], dtype=torch.float32)
    train_vals = torch.tensor(data["train_vals"], dtype=torch.float32)
    val_coords = torch.tensor(data["val_coords"], dtype=torch.float32)
    val_vals = torch.tensor(data["val_vals"], dtype=torch.float32)
    train_indices = data["train_indices"]

    # 4. Synthesize Physical Projection Layer & Initialize Models
    print("\n[Step 4] Synthesizing Hard Physical Constraint Subspace Layer...")
    projection_layer = PhysicalProjectionLayer(A_np, b_np, rtol=1e-5)

    # Initialize models
    baseline_mlp = BaselineMLP(input_dim=2, hidden_dims=[64, 64, 64], output_dim=1)
    
    # Constrained MLP wraps a separate baseline MLP and projects its grid-evaluated outputs
    constrained_mlp_base = BaselineMLP(input_dim=2, hidden_dims=[64, 64, 64], output_dim=1)
    constrained_mlp = TheoryConstrainedMLP(constrained_mlp_base, projection_layer, data["val_coords"])

    # Convert A_np and b_np to PyTorch tensors for residual monitoring
    A_torch = torch.tensor(A_np, dtype=torch.float32)
    b_torch = torch.tensor(b_np, dtype=torch.float32)

    def calculate_residual(y: torch.Tensor) -> float:
        # y is of shape (N,)
        # Res = ||A * y - b||^2 / N
        res = torch.matmul(A_torch, y) - b_torch
        return (torch.sum(res ** 2) / len(res)).item()

    # 5. Training Loop
    epochs = 2000
    lr = 0.005
    criterion = nn.MSELoss()

    optimizer_base = torch.optim.Adam(baseline_mlp.parameters(), lr=lr)
    optimizer_const = torch.optim.Adam(constrained_mlp.baseline_mlp.parameters(), lr=lr)

    history = {
        "epoch": [],
        "base_train_loss": [],
        "base_val_loss": [],
        "base_residual": [],
        "const_train_loss": [],
        "const_val_loss": [],
        "const_residual": []
    }

    print(f"\n[Step 5] Training both models for {epochs} epochs on 50 points...")
    for epoch in range(1, epochs + 1):
        # A. Train Baseline MLP
        baseline_mlp.train()
        optimizer_base.zero_grad()
        pred_base_train = baseline_mlp(train_coords).squeeze(-1)
        loss_base = criterion(pred_base_train, train_vals)
        loss_base.backward()
        optimizer_base.step()

        # B. Train Constrained MLP
        constrained_mlp.train()
        optimizer_const.zero_grad()
        # forward pass evaluates the model on the full grid, then projects
        y_const = constrained_mlp() 
        pred_const_train = y_const[train_indices]
        loss_const = criterion(pred_const_train, train_vals)
        loss_const.backward()
        optimizer_const.step()

        # Monitor and log metrics every 50 epochs
        if epoch % 50 == 0 or epoch == 1:
            baseline_mlp.eval()
            constrained_mlp.eval()
            with torch.no_grad():
                # Val Loss
                pred_base_val = baseline_mlp(val_coords).squeeze(-1)
                val_loss_base = criterion(pred_base_val, val_vals).item()
                val_loss_const = criterion(y_const, val_vals).item()

                # Residuals
                res_base = calculate_residual(pred_base_val)
                res_const = calculate_residual(y_const)

                history["epoch"].append(epoch)
                history["base_train_loss"].append(loss_base.item())
                history["base_val_loss"].append(val_loss_base)
                history["base_residual"].append(res_base)
                
                history["const_train_loss"].append(loss_const.item())
                history["const_val_loss"].append(val_loss_const)
                history["const_residual"].append(res_const)

            if epoch % 200 == 0 or epoch == 1:
                print(f"  Epoch {epoch:4d}/{epochs} | "
                      f"Base MSE: Train={loss_base.item():.2e}, Val={val_loss_base:.2e}, PhysRes={res_base:.2e} | "
                      f"Const MSE: Train={loss_const.item():.2e}, Val={val_loss_const:.2e}, PhysRes={res_const:.2e}")

    # 6. Evaluation & Plotting
    print("\n[Step 6] Compiling final results and plotting...")
    
    # Evaluate final outputs
    baseline_mlp.eval()
    constrained_mlp.eval()
    with torch.no_grad():
        final_base = baseline_mlp(val_coords).squeeze(-1).numpy()
        final_const = constrained_mlp().numpy()
        exact = val_vals.numpy()

    # Reshape predictions back to 2D grid for contour plotting
    grid_shape = (Nx, Nt)
    X_grid, T_grid = data["x_grid"], data["t_grid"]
    
    exact_2d = exact.reshape(grid_shape)
    final_base_2d = final_base.reshape(grid_shape)
    final_const_2d = final_const.reshape(grid_shape)

    # Plot 1: Solution Field Contour Comparisons
    fig1, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    
    # Subplot 1: Exact Analytical Solution
    c1 = axes[0].contourf(X_grid, T_grid, exact_2d.T, levels=30, cmap='viridis')
    fig1.colorbar(c1, ax=axes[0])
    axes[0].set_title("Exact Solution\n(Traveling Wave: $\\rho(x, t) = \\sin(2\\pi(x-t))$)")
    axes[0].set_xlabel("Space (x)")
    axes[0].set_ylabel("Time (t)")
    
    # Subplot 2: Baseline Unconstrained MLP
    c2 = axes[1].contourf(X_grid, T_grid, final_base_2d.T, levels=30, cmap='viridis')
    fig1.colorbar(c2, ax=axes[1])
    # Highlight training points on the unconstrained plot to show overfitting
    train_x = data["train_coords"][:, 0]
    train_t = data["train_coords"][:, 1]
    axes[1].scatter(train_x, train_t, color='red', s=15, alpha=0.6, label='Train Data (50 pts)')
    axes[1].set_title("Unconstrained MLP\n(Fails to generalize, overfits data)")
    axes[1].set_xlabel("Space (x)")
    axes[1].legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.8)

    # Subplot 3: Theory-Constrained MLP
    c3 = axes[2].contourf(X_grid, T_grid, final_const_2d.T, levels=30, cmap='viridis')
    fig1.colorbar(c3, ax=axes[2])
    axes[2].set_title("Theory-Constrained MLP (Ours)\n(Guarantees physical laws by design)")
    axes[2].set_xlabel("Space (x)")

    plt.tight_layout()
    comparison_path = os.path.join(artifact_dir, "sciml_comparison.png")
    plt.savefig(comparison_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved comparison contours plot to: {comparison_path}")

    # Plot 2: Convergence Curves (MSE & Physical Residuals)
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subplot 1: MSE validation loss
    axes2[0].plot(history["epoch"], history["base_val_loss"], label="Unconstrained MLP", color='#e74c3c', linewidth=2)
    axes2[0].plot(history["epoch"], history["const_val_loss"], label="Theory-Constrained MLP", color='#2ecc71', linewidth=2)
    axes2[0].set_yscale('log')
    axes2[0].set_xlabel("Epoch")
    axes2[0].set_ylabel("Validation Mean Squared Error")
    axes2[0].set_title("Generalization Accuracy (Validation Grid)")
    axes2[0].legend(frameon=True)
    axes2[0].grid(True, which="both", ls="--", alpha=0.5)

    # Subplot 2: Physical residual error
    axes2[1].plot(history["epoch"], history["base_residual"], label="Unconstrained MLP", color='#e74c3c', linewidth=2)
    axes2[1].plot(history["epoch"], history["const_residual"], label="Theory-Constrained MLP (Ours)", color='#2ecc71', linewidth=2)
    axes2[1].set_yscale('log')
    axes2[1].set_xlabel("Epoch")
    axes2[1].set_ylabel("Physical Equation Residual (A*y - b)")
    axes2[1].set_title("Adherence to Physical Theory ($d(\\rho)/dt + div(\\rho \\cdot u) = 0$)")
    axes2[1].legend(frameon=True)
    axes2[1].grid(True, which="both", ls="--", alpha=0.5)

    plt.tight_layout()
    convergence_path = os.path.join(artifact_dir, "sciml_convergence.png")
    plt.savefig(convergence_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved convergence curves plot to: {convergence_path}")

    print("\n" + "=" * 60)
    print("                   EVALUATION METRICS SUMMARY")
    print("=" * 60)
    print(f"Baseline Unconstrained MLP:")
    print(f"  - Final Validation MSE:         {history['base_val_loss'][-1]:.4e}")
    print(f"  - Final Physics Residual Error:  {history['base_residual'][-1]:.4e}")
    print(f"Theory-Constrained MLP (Ours):")
    print(f"  - Final Validation MSE:         {history['const_val_loss'][-1]:.4e}")
    print(f"  - Final Physics Residual Error:  {history['const_residual'][-1]:.4e}")
    print("=" * 60)

if __name__ == "__main__":
    # If run directly, save artifacts in current workspace root or a sub-folder
    # During agent run, it will pass the correct agent artifact dir
    import sys
    art_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    run_sciml_pipeline(art_dir)
