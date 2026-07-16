import sys
import os
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Ensure local package import works
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sciml_compiler.parser import TheoryParser
from sciml_compiler.discretizer import GridDiscretizer
from sciml_compiler.synthesizer import PhysicalProjectionLayer

app = FastAPI(
    title="PhysiCompile API",
    description="Microservice for automated subspace synthesis and hard-constraint projection in SciML",
    version="1.0.0"
)

# ---------------------------------------------------------
# Request/Response Schemas
# ---------------------------------------------------------

class GridConfig(BaseModel):
    Nx: int = Field(..., gt=1, description="Number of grid points in space")
    Nt: int = Field(..., gt=1, description="Number of grid points in time")
    x_min: float = Field(0.0, description="Minimum spatial coordinate")
    x_max: float = Field(1.0, description="Maximum spatial coordinate")
    t_min: float = Field(0.0, description="Minimum temporal coordinate")
    t_max: float = Field(1.0, description="Maximum temporal coordinate")

class ParameterVal(BaseModel):
    value: float = Field(..., description="Numerical value of the parameter")
    dimension: str = Field(..., description="Physical unit dimension string, e.g. L/T")

class TheoryCompileRequest(BaseModel):
    equation: str = Field(..., example="d(rho, t) + v_0 * d(rho, x) = 0", description="String-based physical assertion")
    independent_vars: dict[str, str] = Field(..., example={"x": "L", "t": "T"}, description="Independent variables and dimensions")
    dependent_vars: dict[str, str] = Field(..., example={"rho": "M/L"}, description="Dependent variables (fields) and dimensions")
    parameters: dict[str, ParameterVal] = Field(..., description="Constant physical parameters and dimensions")
    grid: GridConfig = Field(..., description="Coordinate grid configuration")
    bc_type: str = Field("periodic", pattern="^(periodic|dirichlet)$", description="Type of boundary condition")
    ic_values: list[float] = Field(..., description="Initial condition values evaluated on the spatial grid of size Nx")
    unconstrained_predictions: list[list[float]] = Field(..., description="Raw model predictions of shape (batch_size, Nx * Nt)")

class TheoryCompileResponse(BaseModel):
    projected_predictions: list[list[float]] = Field(..., description="Subspace-projected physically compliant values")
    initial_residuals: list[float] = Field(..., description="Physical law residual errors of raw outputs (mean-squared)")
    projected_residuals: list[float] = Field(..., description="Physical law residual errors of projected outputs (mean-squared)")
    message: str = Field(..., description="Status summary message")

# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------

@app.post(
    "/api/v1/compile-and-project",
    response_model=TheoryCompileResponse,
    status_code=status.HTTP_200_OK,
    summary="Compile physical theory and project unconstrained model outputs"
)
async def compile_and_project(req: TheoryCompileRequest):
    # 1. Parse and validate the physical theory
    try:
        parser = TheoryParser()
        for name, dim_str in req.independent_vars.items():
            parser.add_independent_variable(name, dim_str)
        for name, dim_str in req.dependent_vars.items():
            parser.add_dependent_variable(name, dim_str)
        for name, p_val in req.parameters.items():
            parser.add_parameter(name, p_val.value, p_val.dimension)
            
        parsed_eq = parser.parse_equation(req.equation)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Theory validation failed: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Equation parsing error: {str(e)}"
        )

    # 2. Grid Discretization and Constraint Matrix Assembly
    try:
        discretizer = GridDiscretizer(
            x_range=(req.grid.x_min, req.grid.x_max),
            Nx=req.grid.Nx,
            t_range=(req.grid.t_min, req.grid.t_max),
            Nt=req.grid.Nt
        )
        
        # Verify initial conditions dimensions
        if len(req.ic_values) != req.grid.Nx:
            raise ValueError(f"ic_values array size ({len(req.ic_values)}) must match spatial grid size Nx ({req.grid.Nx})")

        # Map spatial grid point coordinates to the corresponding IC index
        ic_fn = lambda x_val: req.ic_values[np.abs(discretizer.x_grid - x_val).argmin()]

        # Compile governing PDE, IC, and BC equations into A * y = b
        A, b = discretizer.compile_constraints(parsed_eq, parser, bc_type=req.bc_type, ic_fn=ic_fn)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Grid discretization failed: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Constraint matrix compilation error: {str(e)}"
        )

    # 3. Subspace Projection execution
    try:
        # Instantiate projection layer
        projection_layer = PhysicalProjectionLayer(A, b, rtol=1e-5)
        
        # Verify predictions dimensions
        y_raw = torch.tensor(req.unconstrained_predictions, dtype=torch.float32)
        if y_raw.ndim == 1:
            y_raw = y_raw.unsqueeze(0)
            
        if y_raw.shape[1] != discretizer.N:
            raise ValueError(
                f"Prediction dimension ({y_raw.shape[1]}) must match grid size Nx * Nt ({discretizer.N})"
            )

        A_torch = torch.tensor(A, dtype=torch.float32)
        b_torch = torch.tensor(b, dtype=torch.float32)

        def calculate_batch_residuals(y_tensor: torch.Tensor) -> list[float]:
            # ||A * y - b||^2 / N_constraints
            res = torch.matmul(y_tensor, A_torch.t()) - b_torch.unsqueeze(0)
            mse = torch.mean(res ** 2, dim=1)
            return mse.tolist()

        # Compute residuals of raw unconstrained inputs
        initial_res = calculate_batch_residuals(y_raw)

        # Apply the projection
        with torch.no_grad():
            y_constrained = projection_layer(y_raw)

        # Compute residuals after projection
        projected_res = calculate_batch_residuals(y_constrained)

        # Convert tensor back to Python lists
        projected_predictions = y_constrained.tolist()

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Projection layer error: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal execution error: {str(e)}"
        )

    return TheoryCompileResponse(
        projected_predictions=projected_predictions,
        initial_residuals=initial_res,
        projected_residuals=projected_res,
        message="Theory compilation and subspace projection successful."
    )


@app.get(
    "/health",
    status_code=status.HTTP_200_OK,
    summary="Perform microservice health check"
)
async def health_check():
    return {
        "status": "healthy",
        "service": "PhysiCompile API",
        "pytorch_version": torch.__version__,
        "device": "cpu"
    }
