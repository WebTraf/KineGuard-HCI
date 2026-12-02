# Build from the project root:  docker build -f website/Dockerfile -t kineguard .
FROM python:3.11-slim
WORKDIR /app
COPY website/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY models/kinefusion_bundle.joblib ./models/kinefusion_bundle.joblib
COPY results/benchmark_metrics.json ./results/benchmark_metrics.json
COPY data/demo_surgical_mri_session.csv data/demo_midas_touch_challenge.csv ./data/
COPY class_demo/kineguard_class_demo.csv ./class_demo/
COPY sample_sessions ./sample_sessions
COPY figures ./figures
COPY paper/Term_Paper_Final_24MCCE02_Nitai_Dasa_Agrawal.pdf ./paper/
COPY website ./website
EXPOSE 5050
CMD ["gunicorn", "--chdir", "website", "server:app", "--bind", "0.0.0.0:5050", "--workers", "2"]
