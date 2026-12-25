# The Streamlit dashboard, ready for Azure Container Apps (infra/main.bicep) or any container host.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TRIAGE_OUTPUT_DIR=/app/output

WORKDIR /app
COPY requirements.txt requirements-cloud.txt ./
RUN pip install -r requirements-cloud.txt

COPY . .
RUN useradd --create-home --uid 10001 triage && chown -R triage /app/output
USER triage

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health').status == 200 else 1)"

# Headless, no usage stats, listen on all interfaces. XSRF protection stays on (Streamlit's default).
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
