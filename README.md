# MLOps Batch Job

This project implements a minimal MLOps-style batch processing pipeline in Python.

## Features

- YAML configuration
- Deterministic execution using seed
- Rolling mean signal generation
- Structured metrics output
- Detailed logging
- Dockerized deployment

---

## Local Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Docker Build

```bash
docker build -t mlops-task .
```

---

## Docker Run

```bash
docker run --rm mlops-task
```

---

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 49,
  "seed": 42,
  "status": "success"
}
```

---

## Output Files

- `metrics.json` → machine-readable metrics output
- `run.log` → execution logs

---

## Validation Handled

The application validates:

- Missing input file
- Empty CSV
- Invalid CSV format
- Missing `close` column
- Invalid config structure
- Missing config fields

---

## Tech Stack

- Python 3.9
- pandas
- numpy
- PyYAML
- Docker