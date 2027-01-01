# Tomato Classifier Service

Everything you need to run both a virtualized instance of the Tomato Classifier Service, or a Docker container image instance is inside of this `./service` directory.  Here is anexplanation of the key files:

- The web service project is defined inside of the `pyproject.toml` file
- The FastAPI application and prediction code are contained in the `predict.py` file copied from `./development`
- The tuned convolutional neural network model configuration is inside of the `tomato__MobileNet_V3_Small__epoch_08__2026-12-24_12-11-15.pth` checkpoint.  (Copy the best checkpoint file from `./development/checkpoints`.)
- The virtual python environment is defined inside of the `pyproject.toml` file
- The virtual python environment is stored inside of the `.venv` directory
- The docker container instance instructions are inside of `Dockerfile` file

MAINTENANCE:
This application is intended to be easily maintainable whenever the training weights need to be adjusted.
1. Copy the improved checkpoint file to the root directory
2. Update the `predict.py` acript to reference the improved checkpoint by modifying line 43 to use the name of the improved checkpoint file.