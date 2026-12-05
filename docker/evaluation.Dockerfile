# Evaluation — SageMaker Processing job.
#
# Build from the REPO ROOT:
#   docker build -f docker/evaluation.Dockerfile -t <acct>.dkr.ecr.<region>.amazonaws.com/ml-evaluation:latest .
#
# Evaluation is a Processing job, not a Training one, so the model arrives as an
# INPUT channel rather than from SM_MODEL_DIR. SageMaker untars the training
# step's model.tar.gz into /opt/ml/processing/input/model, which is why the
# stage reads a plain directory and not an archive.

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

RUN mkdir -p /opt/ml/processing/input/model \
             /opt/ml/processing/input/test \
             /opt/ml/processing/output

ENTRYPOINT ["python", "-m", "src.pipeline.evaluation"]
