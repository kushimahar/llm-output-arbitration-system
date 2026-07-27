FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/data

# Runtime configuration (all optional -- with none of these set, every
# critic + the adjudicator runs the offline mock heuristics):
#   OPENAI_API_KEY, ANTHROPIC_API_KEY  - enable the accuracy/logic critics
#   OLLAMA_HOST                         - enable the completeness critic
#   ACCURACY_PROVIDER / LOGIC_PROVIDER / COMPLETENESS_PROVIDER / ADJUDICATOR_PROVIDER
#                                        - force a specific provider per role
EXPOSE 8000 8501

# Default: run the API. Override the command to run Streamlit instead:
#   docker run -p 8501:8501 arbitration-system streamlit run streamlit_app.py --server.address 0.0.0.0
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
