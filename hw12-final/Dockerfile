# Base image pinned by digest. Get it with:  make pin-digest
FROM python:3.13-slim@sha256:REPLACE_WITH_DIGEST
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
COPY . .
CMD ["make", "verify"]
