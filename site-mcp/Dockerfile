FROM docker:cli AS docker-cli

FROM python:3.12-slim

# Copy only the static docker CLI binary (no apt-get or GPG keys needed)
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY site_server.py .
RUN mkdir -p /app/logs && chmod -R 777 /app

EXPOSE 8001

CMD ["uvicorn", "site_server:app", "--host", "0.0.0.0", "--port", "8001"]
