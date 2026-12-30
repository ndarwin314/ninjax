FROM python:3.14.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    XLA_PYTHON_CLIENT_PREALLOCATE=false

WORKDIR /opt/ninjax
COPY requirements.txt requirements-cuda.txt ./
RUN python -m pip install --no-cache-dir --no-compile -r requirements-cuda.txt

COPY ninjax/ ninjax/
COPY unit_tests/ unit_tests/
COPY tools/ tools/
COPY docs/experiments/phase-six-a.md docs/experiments/
COPY docs/mechanics/ docs/mechanics/
COPY main.py pytest.ini ./

# Jumanji imports tree, which dm-env 1.x installs as a dependency.
RUN python -m pip install --no-cache-dir --no-compile dm-env==1.6

CMD ["sleep", "infinity"]
