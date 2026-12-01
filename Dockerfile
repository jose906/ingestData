FROM python:3.12-slim

WORKDIR /app


COPY requirements.txt .

RUN pip install --upgrade pip
RUN pip install --no-cache-dir --only-binary=scikit-learn -r requirements.txt \
    && python -c "import sklearn"

COPY . .

ENV PORT=8080

EXPOSE 8080

CMD exec gunicorn --bind :$PORT --workers 1 --threads ${GUNICORN_THREADS:-16} --timeout ${GUNICORN_TIMEOUT:-300} main:app
