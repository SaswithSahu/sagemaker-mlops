# Preprocessing — SageMaker Processing job.
#
# Build from the REPO ROOT so src/ and requirements.txt are in context:
#   docker build -f docker/preprocessing.Dockerfile -t <acct>.dkr.ecr.<region>.amazonaws.com/ml-preprocessing:latest .
#
# SageMaker mounts the ProcessingInput/Output channels at /opt/ml/processing/*
# and runs the image's ENTRYPOINT. Nothing is baked in: INPUT_DIR and OUTPUT_DIR
# override the container paths if a step wires them elsewhere.

FROM python:3.11-slim

# PYTHONUNBUFFERED is not optional — without it CloudWatch shows nothing until
# the process exits, which makes a failing job look like a silent hang.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/opt/program

WORKDIR /opt/program

# Dependencies first: this layer is cached across source-only changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# Create the channel mount points so a local `docker run` behaves like the real
# job even when nothing is mounted over them.
RUN mkdir -p /opt/ml/processing/input /opt/ml/processing/output

ENTRYPOINT ["python", "-m", "src.pipeline.preprocessing"]
