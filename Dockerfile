# The mobility-type API in a small image.
#   build:  docker build -t hidden-districts-api:1.0.0 .
#   run:    docker run --rm -p 8000:8000 hidden-districts-api:1.0.0
#   check:  curl http://localhost:8000/health
FROM python:3.12-slim

# no .pyc files, and print logs straight away
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# install the libraries first: this layer is reused as long as requirements-api.txt does not change
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# then the code and the trained model (the only files the service needs)
COPY app/ app/
COPY models/mobility_type_model.joblib models/mobility_type_model.joblib

# do not run as root inside the container
RUN useradd --create-home apiuser
USER apiuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
