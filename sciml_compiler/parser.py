import re
import sympy
from sympy.parsing.sympy_parser import parse_expr

class Dimension:
    """Represents a physical dimension in the MLT system: Mass (M), Length (L), Time (T)."""
    def __init__(self, M=0, L=0, T=0):
        self.M = float(M)
        self.L = float(L)
        self.T = float(T)

    def __mul__(self, other):
        if not isinstance(other, Dimension):
            raise TypeError("Can only multiply Dimension objects")
        return Dimension(self.M + other.M, self.L + other.L, self.T + other.T)

    def __truediv__(self, other):
        if not isinstance(other, Dimension):
            raise TypeError("Can only divide Dimension objects")
        return Dimension(self.M - other.M, self.L - other.L, self.T - other.T)

    def __pow__(self, power):
        if not isinstance(power, (int, float)):
            raise TypeError("Power must be a number")
        return Dimension(self.M * power, self.L * power, self.T * power)

    def __eq__(self, other):
        if not isinstance(other, Dimension):
            return False
        # Avoid float precision issues
        return abs(self.M - other.M) < 1e-7 and abs(self.L - other.L) < 1e-7 and abs(self.T - other.T) < 1e-7

    def __repr__(self):
        parts = []
        if self.M != 0: parts.append(f"M^{int(self.M)}" if self.M != 1 else "M")
        if self.L != 0: parts.append(f"L^{int(self.L)}" if self.L != 1 else "L")
        if self.T != 0: parts.append(f"T^{int(self.T)}" if self.T != 1 else "T")
        if not parts:
            return "Dimensionless"
        return " * ".join(parts)


def parse_dimension_str(dim_str: str) -> Dimension:
    """Parses a dimension string like 'M/L', 'L/T^2', or '1' using SymPy parser."""
    dim_str = dim_str.strip().replace('^', '**')
    if dim_str in ("Dimensionless", "1", "", "dimensionless"):
        return Dimension()

    # Define sympy symbols for base dimensions
    M, L, T = sympy.symbols('M L T')
    try:
        expr = parse_expr(dim_str, local_dict={'M': M, 'L': L, 'T': T})
    except Exception as e:
        raise ValueError(f"Could not parse dimension string '{dim_str}': {e}")

    def get_power(expr, sym):
        # Isolate the symbol by setting other base symbols to 1
        isolated = expr.subs({s: 1 for s in (M, L, T) if s != sym})
        if isolated == 1:
            return 0
        if isinstance(isolated, sympy.Pow):
            return float(isolated.exp)
        if isolated == sym:
            return 1
        try:
            return float(isolated)
        except Exception:
            return 0.0

    return Dimension(
        M=get_power(expr, M),
        L=get_power(expr, L),
        T=get_power(expr, T)
    )


def check_dimensions(expr: sympy.Expr, symbol_dims: dict) -> Dimension:
    """Recursively checks and infers the Dimension of a SymPy expression."""
    if isinstance(expr, (int, float, sympy.core.numbers.Number)):
        return Dimension()

    if isinstance(expr, sympy.Symbol):
        if expr in symbol_dims:
            return symbol_dims[expr]
        else:
            # Default to dimensionless for symbols not in the dictionary (like pi, etc.)
            return Dimension()

    if isinstance(expr, sympy.Derivative):
        f = expr.args[0]
        dim = check_dimensions(f, symbol_dims)
        for var_order in expr.args[1:]:
            if isinstance(var_order, (tuple, sympy.Tuple, list)):
                var = var_order[0]
                order = int(var_order[1])
            else:
                var = var_order
                order = 1
            var_dim = check_dimensions(var, symbol_dims)
            dim = dim / (var_dim ** order)
        return dim

    if isinstance(expr, sympy.Add):
        dims = [check_dimensions(arg, symbol_dims) for arg in expr.args]
        first_dim = dims[0]
        for idx, d in enumerate(dims[1:]):
            if d != first_dim:
                raise ValueError(
                    f"Dimensional mismatch in addition: term '{expr.args[0]}' has dimension [{first_dim}], "
                    f"but term '{expr.args[idx+1]}' has dimension [{d}] in expression: {expr}"
                )
        return first_dim

    if isinstance(expr, sympy.Mul):
        dim = Dimension()
        for arg in expr.args:
            dim = dim * check_dimensions(arg, symbol_dims)
        return dim

    if isinstance(expr, sympy.Pow):
        base, exp = expr.args
        base_dim = check_dimensions(base, symbol_dims)
        exp_dim = check_dimensions(exp, symbol_dims)
        if exp_dim != Dimension():
            raise ValueError(f"Exponent in power must be dimensionless, got [{exp_dim}] in expression: {expr}")
        
        if isinstance(exp, (int, float, sympy.core.numbers.Number)):
            return base_dim ** float(exp)
        else:
            if base_dim != Dimension():
                raise ValueError(f"Cannot raise a dimensioned base [{base_dim}] to a symbolic exponent: {expr}")
            return Dimension()

    if isinstance(expr, sympy.Function):
        # Standard transcendental functions must have dimensionless arguments and return dimensionless values
        for arg in expr.args:
            arg_dim = check_dimensions(arg, symbol_dims)
            if arg_dim != Dimension():
                raise ValueError(f"Argument to function {expr.func} must be dimensionless, got [{arg_dim}] in: {expr}")
        return Dimension()

    raise ValueError(f"Unsupported SymPy expression type {type(expr)}: {expr}")


class TheoryParser:
    """Parses and validates a physical domain theory consisting of variables, parameters, and equations."""
    def __init__(self):
        self.independent_vars = {}  # name -> Dimension
        self.dependent_vars = {}    # name -> Dimension
        self.parameters = {}        # name -> (val, Dimension)
        self.symbols_map = {}       # name -> SymPy Symbol
        self.symbol_dims = {}       # SymPy Symbol -> Dimension

    def add_independent_variable(self, name: str, dim_str: str):
        dim = parse_dimension_str(dim_str)
        self.independent_vars[name] = dim
        sym = sympy.Symbol(name)
        self.symbols_map[name] = sym
        self.symbol_dims[sym] = dim

    def add_dependent_variable(self, name: str, dim_str: str):
        dim = parse_dimension_str(dim_str)
        self.dependent_vars[name] = dim
        sym = sympy.Symbol(name)
        self.symbols_map[name] = sym
        self.symbol_dims[sym] = dim

    def add_parameter(self, name: str, value: float, dim_str: str):
        dim = parse_dimension_str(dim_str)
        self.parameters[name] = (value, dim)
        sym = sympy.Symbol(name)
        self.symbols_map[name] = sym
        self.symbol_dims[sym] = dim

    def parse_equation(self, eq_str: str) -> dict:
        """Parses a string-based equation, performs dimensional analysis, and returns the UIR representation."""
        if "=" not in eq_str:
            raise ValueError("Equation must contain '='")

        lhs_str, rhs_str = eq_str.split("=")
        
        # We define a custom function d(...) that returns a Derivative.
        # This will be mapped in the SymPy evaluation environment.
        # d(f, var) or d(f, var, order)
        def d_func(f, *args):
            return sympy.Derivative(f, *args)

        local_dict = {name: sym for name, sym in self.symbols_map.items()}
        local_dict['d'] = d_func
        local_dict['Derivative'] = sympy.Derivative

        try:
            lhs_expr = parse_expr(lhs_str.strip(), local_dict=local_dict)
            rhs_expr = parse_expr(rhs_str.strip(), local_dict=local_dict)
        except Exception as e:
            raise ValueError(f"Failed to parse equation '{eq_str}': {e}")

        # Check dimensions of LHS and RHS
        lhs_dim = check_dimensions(lhs_expr, self.symbol_dims)
        rhs_dim = check_dimensions(rhs_expr, self.symbol_dims)

        # A numeric 0 can take any dimension in physics
        if rhs_expr == 0 or (isinstance(rhs_expr, (int, float, sympy.core.numbers.Number)) and float(rhs_expr) == 0.0):
            rhs_dim = lhs_dim
        elif lhs_expr == 0 or (isinstance(lhs_expr, (int, float, sympy.core.numbers.Number)) and float(lhs_expr) == 0.0):
            lhs_dim = rhs_dim

        if lhs_dim != rhs_dim:
            raise ValueError(
                f"Dimensional mismatch: LHS has dimension [{lhs_dim}], "
                f"but RHS has dimension [{rhs_dim}] in equation: {eq_str}"
            )

        # Subtract RHS from LHS to get homogeneous form: LHS - RHS = 0
        eq_expr = lhs_expr - rhs_expr

        return {
            "expression": eq_expr,
            "dimension": lhs_dim,
            "original_string": eq_str
        }

    def get_uir(self) -> dict:
        """Returns the structured Universal Intermediate Representation (UIR)."""
        return {
            "independent_variables": {k: str(v) for k, v in self.independent_vars.items()},
            "dependent_variables": {k: str(v) for k, v in self.dependent_vars.items()},
            "parameters": {k: {"value": v[0], "dimension": str(v[1])} for k, v in self.parameters.items()}
        }
