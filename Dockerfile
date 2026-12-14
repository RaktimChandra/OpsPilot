FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY opspilot ./opspilot
RUN pip install --no-cache-dir ".[serve]"
ENV OPSPILOT_DB=/data/opspilot.db
VOLUME ["/data"]
EXPOSE 8000
CMD ["sh", "-c", "opspilot serve --host 0.0.0.0 --port 8000 --store ${OPSPILOT_DB}"]
