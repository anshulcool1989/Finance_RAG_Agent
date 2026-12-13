# For Hugging Face Spaces (Docker SDK) or any container host. Streamlit Cloud does not need it.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Build chunks and the vector index at image build time so the app starts instantly.
RUN python -m rag.ingest
ENV PORT=7860
EXPOSE 7860
CMD streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0
