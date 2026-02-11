# MDE Project

DATASET_DOWNLOAD_URL := "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"
DATASET_DOWNLOAD_DIR := "data/nyu_depth_v2/raw"

_default:
    @just --list --unsorted

# Download and prepare the dataset
prepare-dataset:
    mkdir -p "${DATASET_DOWNLOAD_DIR}"
    wget "${DATASET_DOWNLOAD_URL}" -P "${DATASET_DOWNLOAD_DIR}"
    ls -lha "${DATASET_DOWNLOAD_DIR}"

# Run Python with UV environment
python *args:
    @uv run python {{ args }}

# Run unit tests
pytest *args:
    @uv run pytest {{ args }}

# Lint the workspace
lint:
    @uv run black .
