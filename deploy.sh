#!/bin/bash
set -e

echo "[1/6] Checking if Docker daemon is running..."
if ! command -v docker &> /dev/null; then
    echo "  Error: Docker CLI command not found. Please install Docker."
    exit 1
fi

if ! docker info &> /dev/null; then
    echo "  Error: Docker daemon is not running. Please start Docker."
    exit 1
fi
echo "  Docker is running."

echo ""
echo "[2/6] Building multi-stage Docker image..."
docker build -t physicompile-core:latest .
echo "  Image successfully built and tagged as physicompile-core:latest."

echo ""
echo "[3/6] Cleaning up any old containers named 'physicompile-service'..."
docker stop physicompile-service &>/dev/null || true
docker rm physicompile-service &>/dev/null || true
echo "  Cleanup completed."

echo ""
echo "[4/6] Launching container in detached mode mapping host port 8000..."
docker run -d --name physicompile-service -p 8000:8000 physicompile-core:latest
echo "  Container started successfully."

echo ""
echo "[5/6] Polling /health endpoint to verify startup..."
max_retries=20
for ((i=1; i<=max_retries; i++)); do
    if curl -s -f http://localhost:8000/health &>/dev/null; then
        echo "  Container is healthy! Response:"
        curl -s http://localhost:8000/health
        echo ""
        break
    fi
    if [ $i -eq $max_retries ]; then
        echo "  Error: Timed out waiting for microservice health check to pass."
        exit 1
    fi
    echo "  [$i/$max_retries] Waiting for server..."
    sleep 1.5
done

echo ""
echo "[6/6] Sending mock physical projection request to endpoint..."
# Construct mock request payload (1D Continuity equation)
PAYLOAD=$(cat <<EOF
{
  "equation": "d(rho, t) + v_0 * d(rho, x) = 0",
  "independent_vars": {"x": "L", "t": "T"},
  "dependent_vars": {"rho": "M/L"},
  "parameters": {
    "v_0": {"value": 1.0, "dimension": "L/T"}
  },
  "grid": {
    "Nx": 10,
    "Nt": 10,
    "x_min": 0.0,
    "x_max": 1.0,
    "t_min": 0.0,
    "t_max": 1.0
  },
  "bc_type": "periodic",
  "ic_values": [0.0, 0.64, 0.98, 0.86, 0.34, -0.34, -0.86, -0.98, -0.64, 0.0],
  "unconstrained_predictions": [
    [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
  ]
}
EOF
)

start_time=$(date +%s%N)
RESPONSE=$(curl -s -w "\n%{http_code}" -X POST -H "Content-Type: application/json" -d "$PAYLOAD" http://localhost:8000/api/v1/compile-and-project)
end_time=$(date +%s%N)

# Extract body and status code
HTTP_STATUS=$(echo "$RESPONSE" | tail -n1)
HTTP_BODY=$(echo "$RESPONSE" | sed '$d')

# Calculate duration in ms
duration=$(( (end_time - start_time) / 1000000 ))

echo "  API Latency: ${duration} ms"
echo "  HTTP Status Code: ${HTTP_STATUS}"

if [ "$HTTP_STATUS" -ne 200 ]; then
    echo "  Error: POST request failed with status ${HTTP_STATUS}."
    echo "  Response body: ${HTTP_BODY}"
    exit 1
fi

echo "  Response Body Summary:"
echo "$HTTP_BODY" | python -c "import sys, json; data=json.load(sys.stdin); print(f'  - Message: {data[\"message\"]}\n  - Initial Residual: {data[\"initial_residuals\"][0]:.6e}\n  - Projected Residual: {data[\"projected_residuals\"][0]:.6e}')"

echo ""
echo "Deployment validation finished successfully!"
echo "To view container logs, run: docker logs -f physicompile-service"
echo "To stop the container, run: docker stop physicompile-service"
