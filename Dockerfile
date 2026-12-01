FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --upgrade pip
RUN pip install --no-cache-dir --only-binary=scikit-learn -r requirements.txt \
    && python -c "import ctypes; ctypes.CDLL('libgomp.so.1'); import sklearn"

COPY . .

ENV PORT=8080

EXPOSE 8080

CMD exec gunicorn --bind :$PORT --workers 1 --threads ${GUNICORN_THREADS:-16} --timeout ${GUNICORN_TIMEOUT:-300} main:app
