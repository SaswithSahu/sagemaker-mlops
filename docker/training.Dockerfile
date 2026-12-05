# Training — SageMaker Training job.
#
# Build from the REPO ROOT:
#   docker build -f docker/training.Dockerfile -t <acct>.dkr.ecr.<region>.amazonaws.com/ml-training:latest .
#
# This image differs from the two Processing images in one important way:
# SageMaker starts a training container as `docker run <image> train`, appending
# the literal argument `train`. So there is NO ENTRYPOINT here — instead an
# executable named `train` sits on PATH. Declaring an ENTRYPOINT would make
# SageMaker pass "train" as an argument to it and the job would fail to start.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/opt/program

WORKDIR /opt/program

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# The entrypoint script. `sed` strips CR characters: this repo is developed on
# Windows, and a CRLF line ending on the shebang makes Linux fail the exec with
# a confusing "no such file or directory" that names the interpreter, not the file.
COPY docker/train /usr/local/bin/train
RUN sed -i 's/\r$//' /usr/local/bin/train \
    && chmod +x /usr/local/bin/train

# SageMaker mounts channels under /opt/ml/input/data/<channel> and collects
# /opt/ml/model into model.tar.gz.
RUN mkdir -p /opt/ml/input/data /opt/ml/model /opt/ml/output/data

# No ENTRYPOINT by design (see above). CMD only affects a bare `docker run`;
# SageMaker always overrides it with `train`.
CMD ["train"]
