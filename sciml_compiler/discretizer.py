import numpy as np
import sympy

def generate_1d_derivative_matrices(num_points: int, delta: float):
    """Generates first and second-order 1D finite difference matrices with second-order boundary conditions."""
    # First derivative matrix (D1)
    D1 = np.zeros((num_points, num_points))
    # Interior: Central difference (second-order)
    for i in range(1, num_points - 1):
        D1[i, i - 1] = -0.5 / delta
        D1[i, i + 1] = 0.5 / delta
    # Boundary i=0: Forward difference (second-order)
    D1[0, 0] = -1.5 / delta
    D1[0, 1] = 2.0 / delta
    D1[0, 2] = -0.5 / delta
    # Boundary i=N-1: Backward difference (second-order)
    D1[-1, -1] = 1.5 / delta
    D1[-1, -2] = -2.0 / delta
    D1[-1, -3] = 0.5 / delta

    # Second derivative matrix (D2)
    D2 = np.zeros((num_points, num_points))
    # Interior: Central difference (second-order)
    for i in range(1, num_points - 1):
        D2[i, i - 1] = 1.0 / (delta ** 2)
        D2[i, i] = -2.0 / (delta ** 2)
        D2[i, i + 1] = 1.0 / (delta ** 2)
    # Boundary i=0: Forward difference (second-order)
    D2[0, 0] = 2.0 / (delta ** 2)
    D2[0, 1] = -5.0 / (delta ** 2)
    D2[0, 2] = 4.0 / (delta ** 2)
    D2[0, 3] = -1.0 / (delta ** 2)
    # Boundary i=N-1: Backward difference (second-order)
    D2[-1, -1] = 2.0 / (delta ** 2)
    D2[-1, -2] = -5.0 / (delta ** 2)
    D2[-1, -3] = 4.0 / (delta ** 2)
    D2[-1, -4] = -1.0 / (delta ** 2)

    return D1, D2


class GridDiscretizer:
    """Discretizes physical fields and PDEs on a 2D coordinate grid (x, t) using finite differences."""
    def __init__(self, x_range=(0.0, 1.0), Nx=20, t_range=(0.0, 1.0), Nt=20):
        self.x_range = x_range
        self.Nx = Nx
        self.t_range = t_range
        self.Nt = Nt

        # Coordinates
        self.x_grid = np.linspace(x_range[0], x_range[1], Nx)
        self.t_grid = np.linspace(t_range[0], t_range[1], Nt)
        self.dx = self.x_grid[1] - self.x_grid[0]
        self.dt = self.t_grid[1] - self.t_grid[0]

        # 1D derivative matrices
        self.D1_x, self.D2_x = generate_1d_derivative_matrices(Nx, self.dx)
        self.D1_t, self.D2_t = generate_1d_derivative_matrices(Nt, self.dt)

        # 2D grid flattening info (index = i * Nt + j, where x_i is outer, t_j is inner)
        self.N = Nx * Nt
        self.I_x = np.eye(Nx)
        self.I_t = np.eye(Nt)

        # 2D derivative operators
        # D_x operates on the spatial axis (outer loop)
        self.Dx = np.kron(self.D1_x, self.I_t)
        self.Dxx = np.kron(self.D2_x, self.I_t)
        # D_t operates on the temporal axis (inner loop)
        self.Dt = np.kron(self.I_x, self.D1_t)
        self.Dtt = np.kron(self.I_x, self.D2_t)
        
        # Identity matrix for fields
        self.I = np.eye(self.N)

        # Flattened grid coordinates for evaluation
        X, T = np.meshgrid(self.x_grid, self.t_grid, indexing='ij')
        self.X_flat = X.flatten()
        self.T_flat = T.flatten()

    def get_derivative_operator(self, derivative_expr: sympy.Expr, dep_var: sympy.Symbol, indep_vars: dict) -> np.ndarray:
        """Constructs the Kronecker-based derivative matrix for a SymPy Derivative term."""
        if derivative_expr == dep_var:
            return self.I

        if not isinstance(derivative_expr, sympy.Derivative):
            raise ValueError(f"Expected a derivative or the field itself, got: {derivative_expr}")

        # Count the order of derivative for each variable
        orders = {var.name: 0 for var in indep_vars.values()}
        for var_order in derivative_expr.args[1:]:
            if isinstance(var_order, (tuple, sympy.Tuple, list)):
                var, order = var_order[0], int(var_order[1])
            else:
                var, order = var_order, 1
            if var.name in orders:
                orders[var.name] += order
            else:
                raise ValueError(f"Derivative variable '{var.name}' not in independent variables list.")

        x_order = orders.get('x', 0)
        t_order = orders.get('t', 0)

        # Choose the spatial operator
        if x_order == 0:
            Dx_op = self.I_x
        elif x_order == 1:
            Dx_op = self.D1_x
        elif x_order == 2:
            Dx_op = self.D2_x
        else:
            raise NotImplementedError(f"Spatial derivatives of order {x_order} not supported.")

        # Choose the temporal operator
        if t_order == 0:
            Dt_op = self.I_t
        elif t_order == 1:
            Dt_op = self.D1_t
        elif t_order == 2:
            Dt_op = self.D2_t
        else:
            raise NotImplementedError(f"Temporal derivatives of order {t_order} not supported.")

        return np.kron(Dx_op, Dt_op)

    def discretize_equation(self, parsed_eq: dict, parser: sympy.Expr) -> tuple:
        """Discretizes the governing PDE into A_gov * y = b_gov."""
        eq_expr = parsed_eq["expression"]
        dep_var_name = list(parser.dependent_vars.keys())[0]
        dep_var = parser.symbols_map[dep_var_name]
        indep_vars = parser.symbols_map  # Contains symbols for x, t, parameters

        A_gov = np.zeros((self.N, self.N))
        b_gov = np.zeros(self.N)

        # Expand the expression to handle additions cleanly
        eq_expr = sympy.expand(eq_expr)
        terms = sympy.Add.make_args(eq_expr)

        for term in terms:
            # Find derivatives of dep_var in the term
            dep_derivatives = [sub for sub in term.atoms(sympy.Derivative) if dep_var in sub.atoms()]
            
            if dep_derivatives:
                # If there are derivatives, the dependent part is the derivative
                dep_parts = dep_derivatives
            elif dep_var in term.atoms(sympy.Symbol):
                # No derivatives, but the field itself is present
                dep_parts = [dep_var]
            else:
                # Source term
                dep_parts = []

            if len(dep_parts) > 1:
                raise ValueError(f"Non-linear term or multiple fields in term {term} is not supported.")

            if len(dep_parts) == 0:
                # This is a source term (doesn't depend on dep_var)
                # We evaluate it on the grid and put it in b_gov (with a negative sign)
                # Replace parameters with values
                source_expr = term
                for p_name, (p_val, _) in parser.parameters.items():
                    p_sym = parser.symbols_map[p_name]
                    source_expr = source_expr.subs(p_sym, p_val)

                # Lambdify and evaluate
                x_sym = parser.symbols_map.get('x')
                t_sym = parser.symbols_map.get('t')
                source_fn = sympy.lambdify((x_sym, t_sym), source_expr, "numpy")
                b_gov -= source_fn(self.X_flat, self.T_flat)
            else:
                dep_expr = dep_parts[0]
                coeff_expr = term / dep_expr

                # Verify coefficient doesn't contain the dependent variable
                if dep_var in coeff_expr.atoms():
                    raise ValueError(f"Non-linear term found: {term}")

                # Substitute parameter values in coefficient
                for p_name, (p_val, _) in parser.parameters.items():
                    p_sym = parser.symbols_map[p_name]
                    coeff_expr = coeff_expr.subs(p_sym, p_val)

                # Lambdify coefficient and evaluate on grid
                x_sym = parser.symbols_map.get('x')
                t_sym = parser.symbols_map.get('t')
                coeff_fn = sympy.lambdify((x_sym, t_sym), coeff_expr, "numpy")
                coeff_vals = coeff_fn(self.X_flat, self.T_flat)
                # Ensure it evaluates to an array (if it's a constant)
                if np.isscalar(coeff_vals):
                    coeff_vals = np.full(self.N, coeff_vals)

                # Get derivative operator
                D_op = self.get_derivative_operator(dep_expr, dep_var, parser.symbols_map)
                
                # Multiply term by coefficients: diag(coeff_vals) @ D_op
                A_gov += np.diag(coeff_vals) @ D_op

        return A_gov, b_gov

    def build_boundary_and_initial_constraints(self, parser, bc_type="periodic", ic_fn=None) -> tuple:
        """Assembles boundary and initial condition equations into matrices A_bc, b_bc and A_ic, b_ic."""
        dep_var_name = list(parser.dependent_vars.keys())[0]

        # Initial Conditions: y(x, 0) = ic_fn(x)
        # This corresponds to grid indices where t_j = t_grid[0] (which is 0)
        # i.e., index k = i * Nt + 0 for i in 0..Nx-1
        A_ic = []
        b_ic = []
        if ic_fn is not None:
            for i in range(self.Nx):
                k = i * self.Nt
                row = np.zeros(self.N)
                row[k] = 1.0
                A_ic.append(row)
                b_ic.append(ic_fn(self.x_grid[i]))
        
        A_ic = np.array(A_ic) if A_ic else np.empty((0, self.N))
        b_ic = np.array(b_ic) if b_ic else np.empty(0)

        # Boundary Conditions:
        A_bc = []
        b_bc = []

        if bc_type == "periodic":
            # periodic in space: y(0, t) = y(L, t)
            # i.e., index (0 * Nt + j) - ((Nx - 1) * Nt + j) = 0 for j in 0..Nt-1
            for j in range(self.Nt):
                idx_left = 0 * self.Nt + j
                idx_right = (self.Nx - 1) * self.Nt + j
                row = np.zeros(self.N)
                row[idx_left] = 1.0
                row[idx_right] = -1.0
                A_bc.append(row)
                b_bc.append(0.0)
        elif bc_type == "dirichlet":
            # Dirichlet boundary conditions: y(0, t) = 0, y(L, t) = 0 (or custom values)
            for j in range(self.Nt):
                idx_left = 0 * self.Nt + j
                idx_right = (self.Nx - 1) * self.Nt + j
                
                row_left = np.zeros(self.N)
                row_left[idx_left] = 1.0
                A_bc.append(row_left)
                b_bc.append(0.0)

                row_right = np.zeros(self.N)
                row_right[idx_right] = 1.0
                A_bc.append(row_right)
                b_bc.append(0.0)

        A_bc = np.array(A_bc) if A_bc else np.empty((0, self.N))
        b_bc = np.array(b_bc) if b_bc else np.empty(0)

        return A_ic, b_ic, A_bc, b_bc

    def compile_constraints(self, parsed_eq: dict, parser, bc_type="periodic", ic_fn=None) -> tuple:
        """Assembles the full linear system A * y = b containing PDE, boundary, and initial conditions."""
        A_gov, b_gov = self.discretize_equation(parsed_eq, parser)
        A_ic, b_ic, A_bc, b_bc = self.build_boundary_and_initial_constraints(parser, bc_type, ic_fn)

        # Concatenate constraints
        A_list = []
        b_list = []
        
        # We include PDE on internal points, or everywhere if we do projection.
        # Wait, if we enforce boundary/initial conditions at the boundaries, they might conflict with PDE at the boundaries.
        # However, a projection onto the joint null space will automatically find the consistent solution.
        # Let's stack everything:
        A_list.append(A_gov)
        b_list.append(b_gov)
        
        if A_ic.shape[0] > 0:
            A_list.append(A_ic)
            b_list.append(b_ic)
            
        if A_bc.shape[0] > 0:
            A_list.append(A_bc)
            b_list.append(b_bc)

        A = np.vstack(A_list)
        b = np.concatenate(b_list)

        return A, b
