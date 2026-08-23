FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY predict.py .
COPY model/ ./model/

ENTRYPOINT ["python", "predict.py"]
# Пример запуска:
# docker build -t housing-predictor .
# docker run --rm housing-predictor --median_income 5.2 --housing_median_age 25 \
#   --avg_rooms 6.1 --avg_bedrooms 1.1 --population 900 --households 320 \
#   --avg_occupancy 2.8 --latitude 34.05 --longitude -118.24 --total_bedrooms 350
