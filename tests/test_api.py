import unittest
import math
from fastapi.testclient import TestClient

from main import app

class TestPhysiCompileAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["service"], "PhysiCompile API")

    def test_compile_and_project_success(self):
        Nx = 10
        Nt = 10
        x_grid = [float(i) for i in range(Nx)]
        ic_values = [math.sin(2 * math.pi * x / (Nx - 1)) for x in range(Nx)]
        unconstrained_predictions = [[float(i) for i in range(Nx * Nt)]]

        payload = {
            "equation": "d(rho, t) + v_0 * d(rho, x) = 0",
            "independent_vars": {"x": "L", "t": "T"},
            "dependent_vars": {"rho": "M/L"},
            "parameters": {
                "v_0": {"value": 1.0, "dimension": "L/T"}
            },
            "grid": {
                "Nx": Nx,
                "Nt": Nt,
                "x_min": 0.0,
                "x_max": 1.0,
                "t_min": 0.0,
                "t_max": 1.0
            },
            "bc_type": "periodic",
            "ic_values": ic_values,
            "unconstrained_predictions": unconstrained_predictions
        }

        response = self.client.post("/api/v1/compile-and-project", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        
        self.assertIn("projected_predictions", data)
        self.assertIn("initial_residuals", data)
        self.assertIn("projected_residuals", data)
        
        # Verify residuals have reduced significantly (checking against numerical and discretization limits)
        self.assertLess(data["projected_residuals"][0], 1e-3)

    def test_dimension_mismatch_400(self):
        # We try to add terms of mismatched physical units: d(rho, t) + v_0 * rho = 0
        Nx = 10
        Nt = 10
        ic_values = [1.0] * Nx
        unconstrained_predictions = [[1.0] * (Nx * Nt)]

        payload = {
            "equation": "d(rho, t) + v_0 * rho = 0",
            "independent_vars": {"x": "L", "t": "T"},
            "dependent_vars": {"rho": "M/L"},
            "parameters": {
                "v_0": {"value": 1.0, "dimension": "L/T"}
            },
            "grid": {
                "Nx": Nx,
                "Nt": Nt,
                "x_min": 0.0,
                "x_max": 1.0,
                "t_min": 0.0,
                "t_max": 1.0
            },
            "bc_type": "periodic",
            "ic_values": ic_values,
            "unconstrained_predictions": unconstrained_predictions
        }

        response = self.client.post("/api/v1/compile-and-project", json=payload)
        # Should return 400 Bad Request due to dimension error
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn("detail", data)
        self.assertIn("Theory validation failed", data["detail"])

    def test_non_linear_equation_400(self):
        # We try to compile a non-linear advection equation: d(rho, t) + rho * d(rho, x) = 0
        Nx = 10
        Nt = 10
        ic_values = [1.0] * Nx
        unconstrained_predictions = [[1.0] * (Nx * Nt)]

        payload = {
            "equation": "d(rho, t) + rho * d(rho, t) = 0",
            "independent_vars": {"x": "L", "t": "T"},
            "dependent_vars": {"rho": "1"},  # Dimensionless variable so terms are dimensionally consistent
            "parameters": {},
            "grid": {
                "Nx": Nx,
                "Nt": Nt,
                "x_min": 0.0,
                "x_max": 1.0,
                "t_min": 0.0,
                "t_max": 1.0
            },
            "bc_type": "periodic",
            "ic_values": ic_values,
            "unconstrained_predictions": unconstrained_predictions
        }

        response = self.client.post("/api/v1/compile-and-project", json=payload)
        # Should return 400 Bad Request due to non-linearity error
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn("detail", data)
        self.assertTrue("is not supported" in data["detail"] or "Non-linear term" in data["detail"])

if __name__ == "__main__":
    unittest.main()
