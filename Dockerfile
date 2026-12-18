FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements*.txt ./
ARG SEMANTIC=1
RUN if [ "$SEMANTIC" = "1" ]; then pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt; else pip install -r requirements-core.txt; fi
COPY analyzer analyzer
RUN if [ "$SEMANTIC" = "1" ]; then python -m analyzer.model; fi
COPY .streamlit .streamlit
COPY samples samples
COPY app.py ./
USER 10001
EXPOSE 8501
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.headless=true"]
