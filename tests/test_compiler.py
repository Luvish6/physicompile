import unittest
import numpy as np
import sympy
import torch

from sciml_compiler.parser import Dimension, parse_dimension_str, check_dimensions, TheoryParser
from sciml_compiler.discretizer import GridDiscretizer, generate_1d_derivative_matrices
from sciml_compiler.synthesizer import PhysicalProjectionLayer, compute_pinv_svd

class TestDimensionAndParser(unittest.TestCase):
    def test_dimension_arithmetic(self):
        L = Dimension(L=1)
        T = Dimension(T=1)
        M = Dimension(M=1)

        # Multiplications
        vel_dim = L / T
        self.assertEqual(vel_dim.L, 1.0)
        self.assertEqual(vel_dim.T, -1.0)
        self.assertEqual(vel_dim.M, 0.0)

        acc_dim = vel_dim / T
        self.assertEqual(acc_dim.L, 1.0)
        self.assertEqual(acc_dim.T, -2.0)

        force_dim = M * acc_dim
        self.assertEqual(force_dim.M, 1.0)
        self.assertEqual(force_dim.L, 1.0)
        self.assertEqual(force_dim.T, -2.0)

    def test_dimension_parsing(self):
        d1 = parse_dimension_str("M/L")
        self.assertEqual(d1, Dimension(M=1, L=-1, T=0))

        d2 = parse_dimension_str("L/T^2")
        self.assertEqual(d2, Dimension(M=0, L=1, T=-2))

        d3 = parse_dimension_str("Dimensionless")
        self.assertEqual(d3, Dimension())

    def test_dimensional_analysis_success(self):
        parser = TheoryParser()
        parser.add_independent_variable('x', 'L')
        parser.add_independent_variable('t', 'T')
        parser.add_dependent_variable('rho', 'M/L')
        parser.add_parameter('v_0', 1.5, 'L/T')

        # d(rho, t) + v_0 * d(rho, x) = 0
        # dim of d(rho, t): (M/L)/T = M/(L*T)
        # dim of v_0 * d(rho, x): (L/T) * (M/L)/L = M/(L*T)
        # Dimensions match!
        eq = parser.parse_equation("d(rho, t) + v_0 * d(rho, x) = 0")
        self.assertEqual(eq["dimension"], Dimension(M=1, L=-1, T=-1))

    def test_dimensional_analysis_failure(self):
        parser = TheoryParser()
        parser.add_independent_variable('x', 'L')
        parser.add_independent_variable('t', 'T')
        parser.add_dependent_variable('rho', 'M/L')
        parser.add_parameter('v_0', 1.5, 'L/T')

        # d(rho, t) + v_0 * rho = 0
        # Term 1: M/(L*T)
        # Term 2: (L/T) * (M/L) = M/T
        # Mismatch! Should raise ValueError.
        with self.assertRaises(ValueError):
            parser.parse_equation("d(rho, t) + v_0 * rho = 0")


class TestDiscretizerAndSynthesizer(unittest.TestCase):
    def test_1d_derivative_matrices(self):
        N = 10
        dx = 0.1
        D1, D2 = generate_1d_derivative_matrices(N, dx)

        self.assertEqual(D1.shape, (N, N))
        self.assertEqual(D2.shape, (N, N))

        # Check second-order boundary equations
        # row 0 coefficients of D1 should sum to -1.5 / dx + 2 / dx - 0.5 / dx = 0
        self.assertAlmostEqual(np.sum(D1[0, :3]), 0.0)
        self.assertAlmostEqual(np.sum(D1[-1, -3:]), 0.0)

    def test_discretizer_compilation(self):
        parser = TheoryParser()
        parser.add_independent_variable('x', 'L')
        parser.add_independent_variable('t', 'T')
        parser.add_dependent_variable('rho', 'M/L')
        parser.add_parameter('v_0', 1.0, 'L/T')
        eq = parser.parse_equation("d(rho, t) + v_0 * d(rho, x) = 0")

        Nx, Nt = 10, 10
        discretizer = GridDiscretizer(x_range=(0.0, 1.0), Nx=Nx, t_range=(0.0, 1.0), Nt=Nt)
        
        ic_fn = lambda x: np.sin(2 * np.pi * x)
        A, b = discretizer.compile_constraints(eq, parser, bc_type="periodic", ic_fn=ic_fn)

        # Expected constraint matrix dimensions:
        # A_gov is (N, N), A_ic is (Nx, N), A_bc is (Nt, N)
        # Stacked: (N + Nx + Nt, N) = (100 + 10 + 10, 100) = (120, 100)
        self.assertEqual(A.shape, (120, 100))
        self.assertEqual(b.shape, (120,))

    def test_subspace_projection(self):
        # Create random constraints A * y = b
        np.random.seed(0)
        M, N = 30, 50
        A_np = np.random.randn(M, N)
        # Make sure constraints are consistent by constructing b from a known solution
        y_true = np.random.randn(N)
        b_np = A_np @ y_true

        # Construct projection layer
        layer = PhysicalProjectionLayer(A_np, b_np, rtol=1e-5)

        # Create 10 random unconstrained vectors (batch size = 10)
        y_raw = torch.randn(10, N)
        
        # Project
        y_constrained = layer(y_raw)

        # Verify each vector in the batch satisfies A * y_constrained = b
        A_torch = torch.tensor(A_np, dtype=torch.float32)
        b_torch = torch.tensor(b_np, dtype=torch.float32)

        for i in range(10):
            val = y_constrained[i]
            residual = torch.matmul(A_torch, val) - b_torch
            max_error = torch.max(torch.abs(residual)).item()
            self.assertLess(max_error, 1e-4)


if __name__ == "__main__":
    unittest.main()
