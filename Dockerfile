# CPU inference + evaluation image. Training runs on a GPU (see notebooks/qlora_finetune.ipynb).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY filings ./filings
COPY tests ./tests
COPY data/final ./data/final

# Mount the trained adapter:  -v $PWD/outputs:/app/outputs
ENTRYPOINT ["python", "-m", "filings"]
CMD ["--help"]
