FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PARTLENS_ENABLE_TICKETS=0
COPY requirements.txt requirements-image.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.7,<3" \
    && pip install -r requirements-image.txt
COPY . .
CMD ["python", "serve.py"]
