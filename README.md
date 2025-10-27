# M-XR Material Classification

End-to-end material classification pipeline built around a frozen DINOv2 backbone with a custom trainable head. The repo includes dataset utilities, a training script, Optuna-powered hyperparameter optimization with MLflow tracking, and two FastAPI services: one for model inference and another for rendering prediction overlays on images. Dockerfiles and Kubernetes manifests are provided to run both services together.

## Features
- Dataset bootstrapper for the FMD material dataset with deterministic train/val/test splits.
- Lightweight training loop that exports a TorchScript artifact (`best_model.pt`) after training completes.
- Hyperparameter sweep using Optuna, checkpointing, and MLflow logging (including scripted model artifacts).
- Standalone CLI inference script plus a production-ready FastAPI inference API with MLflow model loading.
- Overlay FastAPI service that annotates images with predicted class and confidence.
- Docker images and Kubernetes manifests for joint deployment of the inference and overlay services.

## Repository Layout
```
download.py                 # Fetches FMD dataset and creates train/val/test splits
train.py                    # Single-run training entry point
hyperparameter_sweep.py     # Optuna study with MLflow logging/checkpointing
inference.py                # CLI helper that runs TorchScript model locally
inference/                  # FastAPI inference service + Dockerfile
overlay/                    # Overlay service + Dockerfile
k8s/                        # Namespace, deployment, service, and dashboard manifests
utils.py                    # Shared dataset/model/training utilities
data/                       # Expected location of FMD dataset + split files
mlruns/, hyper_sweep.db     # MLflow tracking artifacts and Optuna storage (created at runtime)
```

## Prerequisites
- Python 3.10+
- Git, make, and a working compiler toolchain (for PyTorch dependencies)
- [uv](https://github.com/astral-sh/uv) for fast environment management
- Docker and kubectl for containerized deployments

## Environment Setup

### Install Dependencies with uv (recommended)
```bash
pip install uv
uv sync
```

## Data Preparation
The project expects the [Flickr Material Database (FMD)](http://people.csail.mit.edu/celiu/CVPR2010/) under `training/data/` with companion split files (`train.txt`, `val.txt`, `test.txt`).

Use the bundled helper to download and prepare the dataset:
```bash
uv run python download.py --data-dir data --train-ratio 0.7 --val-ratio 0.15
```
The script downloads `FMD.zip`, extracts it under `data/FMD/`, and writes split files consumed by the training scripts.

## Training a Model
Run the training script after the dataset is prepared:
```bash
uv run python train.py --data-dir data --epochs 7 --batch-size 32 --lr 3e-4
```
Key behaviors:
- Automatically selects CUDA → MPS → CPU if `--device` is omitted.
- Uses the frozen DINOv2 ViT-B/14 backbone with a trainable MLP head.
- Logs progress to stdout and keeps the highest validation accuracy seen.
- Exports a TorchScript module to `best_model.pt` when training finishes.

## Hyperparameter Optimization
`hyperparameter_sweep.py` runs an Optuna study (persisted to `hyper_sweep.db`) and logs metrics/artifacts to MLflow (default local backend under `mlruns/`).

```bash
uv run python hyperparameter_sweep.py
```

What it does:
- Samples learning rate, batch size, and epochs across trials.
- Saves checkpoints under `checkpoints/` for resuming the final best run.
- Logs best parameters and metrics to MLflow and exports both the native PyTorch model and a scripted model artifact.
- Honors `cuda`/`mps` devices when available; defaults to CPU otherwise.

### Visualizing hyperparameter optimization
After a successful hyperparamater sweep, optuna persists the study data in the `hyper_sweep.db` database. This can be visualized by running the command below in the folder containing the database

```bash
optuna-dashboard sqlite:///hyper_sweep.db
```
> **_Note:_** current hyper_sweepd.db includes previous runs of the hyperparamater sweep delete for a clean new dashboard 

This allows better exploration of the runs with different hyperparameters snd live tracking

#### Operational Error work around
incase of `sqlalchemy.exc.OperationalError: (sqlite3.OperationalError) disk I/O error` occuring you can run the dashboard of the optuna/optuna-dashboard image. This can be achieved by running the command below.

```bash
docker pull ghcr.io/optuna/optuna-dashboard:latest --platform linux/x86_64
docker run -it --rm -p 127.0.0.1:8080:8080 -v `pwd`:/app -w /app ghcr.io/optuna/optuna-dashboard sqlite:///hyper_sweep.db
```

## Local Inference Options

### TorchScript CLI
After training, classify a single image with the CLI helper:
```bash
uv run python inference.py path/to/image.jpg
```
The script loads `best_model.pt` from the project root and returns JSON with `class` and `confidence`.

### Container Inference Service
The production-facing service lives in `inference/mlflow_inference.py`. It expects an MLflow model (either a run URI or a directory with an MLflow `MLmodel` file) and exposes `/healthz`, `/predict`, and `/predict_and_overlay` endpoints.

Run locally:
```bash
uv run python inference/mlflow_inference.py --host 0.0.0.0 --port 8080
```

To get a prediction locally run:
```bash
curl -s -X POST -F "file=@test_data/metal.jpg" "http://localhost:8080/predict"
```

Important environment variables:
- `MODEL_URI` (default `/app/models`): MLflow model URI or path.
- `OVERLAY_URL` (default `http://localhost:7070`): URL of the overlay service used by `/predict_and_overlay`.
- `THRESHOLD` (default `0.8`): Confidence threshold before requesting an overlay.
- `CLIENT_TIMEOUT`, `HTTP_RETRIES`: HTTP client configuration for overlay requests.

### Overlay Service
`overlay/overlay.py` exposes `/overlay` (multipart image upload) and `/healthz`. It draws the predicted class and confidence onto the image and returns the annotated image stream.

Run locally:
```bash
uv run python overlay/overlay.py --host 0.0.0.0 --port 7070
```

To overlay text on an image, run:
```bash
curl -s -X POST -F "file=@test_data/metal.jpg"  "http://localhost:7070/overlay?predicted_class=metal&confidence=0.91" -o overlay_image.jpg
```

## Container Images
Build images directly from the service directories:
```bash
docker build -t inference-api:latest -f inference/Dockerfile inference
docker build -t overlay-api:latest -f overlay/Dockerfile overlay
```

When running the inference container, mount or bake your MLflow model into `/app/models` (or point `MODEL_URI` elsewhere). Both Dockerfiles create a non-root user and expose health checks on their respective ports.

## Kubernetes Deployment
### API deployment
The `k8s/` manifests provision everything into a dedicated `mxr` namespace:
- `namespace.yaml` – creates the namespace.
- `inference_and_overlay.yaml` – single deployment running both containers side-by-side.
- `svc-inference_and_overlay.yaml` – cluster-internal service exposing ports 8080 (inference) and 7070 (overlay).

Apply the manifests after building/pushing images that your cluster can pull:
```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/inference_and_overlay.yaml
kubectl apply -f k8s/svc-inference_and_overlay.yaml
```
Adjust image references, resource requests, and environment variables to match your registry and runtime.

### Dashboard Deployment
In the `k8s/` folder we have manifests that provision necessary RBAC permissions to visualize the resources being used up in the cluster, is are provisoned in `kubernetes-dashboard` namespace:
- Dashboard service account and RBAC helpers (`dashboard-*.yaml`) for optional Kubernetes dashboard access.

To apply the manifests you need to run

```bash
kubectl apply -f k8s/dashboard-sa.yaml
kubectl apply -f k8s/dashboard-rolebind.yaml
kubectl apply -f k8s/dashboard-secret.yaml
```

after applying the dashboard manifests, make sure you have helm install, if not you can run the commands below

```bash
helm repo add kubernetes-dashboard https://kubernetes.github.io/dashboard/
helm upgrade --install kubernetes-dashboard kubernetes-dashboard/kubernetes-dashboard --create-namespace --namespace kubernetes-dashboard
```

This will deploy the dashboard which you can access as described below

### Deployment usage
The dashboard and APIs have now been deployed on Kubernetes, to access them local. you need to run the following in different shell instance as they are now servers waiting to receive requests.

#### shell 1
```bash
kubectl get pods -n mxr
kubectl port-forward -n mxr svc/inference-and-overlay-svc 8080:8080
```

you can now send requests to the api, to first check the status of the api run

```bash
curl localhost:8080/healthz
```

To send a prediction and overlay request run

```bash
curl -s -X POST -F "file=@test_data/glass.jpg" http://localhost:8080/predict_and_overlay -o k8_out.jpg
```

### shell 2
```bash
kubectl -n kubernetes-dashboard port-forward svc/kubernetes-dashboard-kong-proxy 8443:443
```

for access you need to get the access token for the dasboard which can be accessed by running

```bash
kubectl get secret admin-user -n kubernetes-dashboard -o jsonpath="{.data.token}" | base64 -d
```

you can now access the dashboard on `https://localhost:8443` and paste the token above

## MLflow Tracking
The default MLflow backend stores runs under `mlruns/` in the project root. To inspect experiments:
```bash
mlflow ui --backend-store-uri mlruns --host 0.0.0.0 --port 5000
```

## Next Steps
- Integrate continuous training or evaluation pipelines on new datasets.
- Harden the services (observability, auth) before Internet exposure.
- Deploy optuna and Mlflow servers on the same k8 cluster as the dashboard and APIs
