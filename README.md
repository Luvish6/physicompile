# PhysiCompile: A Deployable Core Infrastructure Library for SciML

[![Live API](https://img.shields.io/badge/Live%20API-Documentation-green)](https://physicompile.onrender.com/docs)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)

**PhysiCompile** is a production-ready, domain-specific symbolic compiler and asynchronous microservice architecture engineered to enforce strict physical compliance on deep learning models by construction. Instead of relying purely on soft regularized loss functions, this framework translates text-based partial differential equations (PDEs) directly into matrix structures to strictly filter out physically impossible AI predictions.

---

## 🚀 Key Features

* **Symbolic Math Engine:** Utilizes `SymPy` and Abstract Syntax Trees (`ast`) to parse continuous physics equations dynamically into high-order finite difference constraint matrices.
* **Exact Physics Enforcement:** Integrates a custom PyTorch projection layer utilizing Singular Value Decomposition (**SVD**) to map unconstrained tensor predictions onto an grid's physical null space, guaranteeing 100% adherence to physical continuity laws.
* **Production REST API:** Built on an asynchronous, high-throughput **FastAPI** web framework featuring robust schema validation for multi-dimensional mathematical streams.
* **Optimized Containerization:** Packaged via a multi-stage `Dockerfile` operating under a secure, non-root user space engineered to stay highly performant within low-memory cloud constraints (< 512MB RAM).
* **Test-Driven Architecture:** Backed by 11 automated unit tests verifying structural parsing, discretization grids, and high-concurrency API routing.

---

## 🛠️ Architecture & Flow
+------------------+       +-----------------------+       +-------------------------+
|  Raw Physics EQ  | ----> | Symbolic Math Parser  | ----> |   Finite Difference     |
|   (Text/String)  |       |  (SymPy / Python AST) |       |   Constraint Matrix (A) |
+------------------+       +-----------------------+       +-------------------------+
|
v
+------------------+       +-----------------------+       +-------------------------+
| Validated Live   | <---- | Custom PyTorch Layer  | <---- | Compute Null Space Sub- |
| Physical Output  |       |   (SVD Projection)    |       | space via torch.linalg  |
+------------------+       +-----------------------+       +-------------------------+
## 🚦 Getting Started (Local Development)

### Prerequisites
* Python 3.10+
* Docker (Optional, for containerized environments)

### 1. Installation & Environment Setup
Clone the repository and install the production dependencies:
bash
git clone [https://github.com/Luvish6/physicompile.git](https://github.com/Luvish6/physicompile.git)
cd physicompile
pip install -r requirements.txt
2. Running Automated Unit Tests
Verify the math compiler and endpoints pass health checks locally:

Bash
pytest tests/
3. Launching the Microservice Locally
Spin up the single-worker asynchronous server:

Bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
Once running, you can access the interactive Swagger documentation suite locally at http://localhost:8000/docs
