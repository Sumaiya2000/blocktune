# BlockTune prediction app (Streamlit) - CPU only
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU build of PyTorch keeps the image small (no CUDA libraries)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

# only what the app needs: code, config, trained models, sample input, evaluation results
COPY src/ src/
COPY app/ app/
COPY configs/ configs/
COPY models/ models/
COPY samples/ samples/
COPY artifacts/ artifacts/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
