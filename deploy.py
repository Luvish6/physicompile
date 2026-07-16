import subprocess
import time
import json
import urllib.request
import urllib.error
import math

def check_docker_running():
    print("[1/6] Checking if Docker daemon is running...")
    try:
        # Run docker info, suppress stdout
        result = subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if result.returncode == 0:
            print("  Docker is running.")
            return True
    except FileNotFoundError:
        pass
    print("  Error: Docker command not found. Please ensure Docker is installed and running.")
    return False

def build_docker_image():
    print("\n[2/6] Building multi-stage Docker image...")
    image_tag = "physicompile-core:latest"
    build_cmd = ["docker", "build", "-t", image_tag, "."]
    
    # Run the build process, streaming output to console
    process = subprocess.Popen(build_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(f"  {line.strip()}")
    process.wait()
    
    if process.returncode != 0:
        raise RuntimeError(f"Docker build failed with exit code: {process.returncode}")
    print(f"  Image successfully built and tagged as {image_tag}.")

def stop_existing_container():
    print("\n[3/6] Cleaning up any old containers named 'physicompile-service'...")
    # Stop container if running
    subprocess.run(["docker", "stop", "physicompile-service"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Remove container if exists
    subprocess.run(["docker", "rm", "physicompile-service"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("  Cleanup completed.")

def run_container():
    print("\n[4/6] Launching container in detached mode mapping host port 8000...")
    run_cmd = [
        "docker", "run", "-d",
        "--name", "physicompile-service",
        "-p", "8000:8000",
        "physicompile-core:latest"
    ]
    result = subprocess.run(run_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to start docker container: {result.stderr.strip()}")
    container_id = result.stdout.strip()[:12]
    print(f"  Container started successfully. ID: {container_id}")

def wait_for_health():
    print("\n[5/6] Polling /health endpoint to verify startup...")
    url = "http://localhost:8000/health"
    max_retries = 20
    for i in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode())
                    print(f"  Container is healthy! Details: {data}")
                    return True
        except (urllib.error.URLError, ConnectionResetError):
            pass
        print(f"  [{i}/{max_retries}] Waiting for server...")
        time.sleep(1.5)
    raise RuntimeError("Timed out waiting for microservice health check to pass.")

def run_api_verification_test():
    print("\n[6/6] Sending mock physical projection request to endpoint...")
    url = "http://localhost:8000/api/v1/compile-and-project"

    # Setup mock request parameters (1D Continuity equation: d(rho,t) + v_0*d(rho,x) = 0)
    Nx = 12
    Nt = 12
    x_grid = [float(val) for val in range(Nx)] # coordinates scale 0..11
    # Initial Condition: rho(x, 0) = sin(2 * pi * x / Nx)
    ic_values = [math.sin(2 * math.pi * x / (Nx - 1)) for x in range(Nx)]
    
    # 1 unconstrained batch of size Nx * Nt = 144 filled with random values
    unconstrained_predictions = [[float(val) for val in range(Nx * Nt)]] # linear ramp as raw prediction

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

    req_data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=req_data,
        headers={'Content-Type': 'application/json'}
    )

    start_time = time.time()
    try:
        with urllib.request.urlopen(req) as response:
            latency = (time.time() - start_time) * 1000 # ms
            status_code = response.status
            response_body = json.loads(response.read().decode())
    except urllib.error.HTTPError as e:
        print(f"  HTTP Error {e.code}: {e.read().decode()}")
        raise
    except Exception as e:
        print(f"  Error sending request: {e}")
        raise

    print(f"  API Latency: {latency:.2f} ms")
    print(f"  HTTP Status Code: {status_code}")
    print(f"  Initial Residual Error:  {response_body['initial_residuals'][0]:.6e}")
    print(f"  Projected Residual Error: {response_body['projected_residuals'][0]:.6e}")
    
    # Verify physical residual is virtually zero
    assert response_body['projected_residuals'][0] < 1e-4, "Physical residual check failed!"
    print("  Verification successful: physical law adherence is mathematically guaranteed!")

if __name__ == "__main__":
    if not check_docker_running():
        exit(1)
    
    try:
        build_docker_image()
        stop_existing_container()
        run_container()
        wait_for_health()
        run_api_verification_test()
        print("\nDeployment validation finished successfully!")
        print("To view container logs, run: docker logs -f physicompile-service")
        print("To stop the container, run: docker stop physicompile-service")
    except Exception as e:
        print(f"\nDeployment failed: {e}")
        exit(1)
