FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py ./
# Pre-download the Silero VAD model so cold starts are fast
RUN python -c "from livekit.plugins import silero; silero.VAD.load()"
CMD ["python", "agent.py", "start"]
