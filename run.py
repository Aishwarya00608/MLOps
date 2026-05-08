import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml


REQUIRED_CONFIG_FIELDS = ["seed", "window", "version"]
REQUIRED_DATA_COLUMNS = ["close"]


def setup_logging(log_file):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )



def write_metrics(output_path, metrics):
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)



def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML format: {str(e)}")

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure")

    for field in REQUIRED_CONFIG_FIELDS:
        if field not in config:
            raise ValueError(f"Missing required config field: {field}")

    return config



def load_dataset(input_path):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if os.path.getsize(input_path) == 0:
        raise ValueError("Input CSV file is empty")

    try:
        # Read lines manually
        with open(input_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # Extract headers
        headers = lines[0].strip().split(",")

        # Split all rows properly
        data = [line.strip().split(",") for line in lines[1:]]

        # Build dataframe
        df = pd.DataFrame(data, columns=headers)

        # Clean columns
        df.columns = df.columns.str.lower().str.strip()

    except Exception as e:
        raise ValueError(f"Invalid CSV format: {str(e)}")

    if df.empty:
        raise ValueError("Dataset contains no rows")

    for col in REQUIRED_DATA_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    return df

def process_data(df, window):
    logging.info("Computing rolling mean")

    # Clean values
    df["close"] = (
        df["close"]
        .astype(str)
        .str.replace('"', '', regex=False)
        .str.strip()
    )

    # Convert to numeric
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    logging.info("Generating signals")

    df["signal"] = np.where(
        df["close"] > df["rolling_mean"],
        1,
        0
    )

    valid_signals = df[df["rolling_mean"].notna()]["signal"]

    return valid_signals

def main():
    parser = argparse.ArgumentParser(description="MLOps Batch Processing Job")

    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")

    args = parser.parse_args()

    setup_logging(args.log_file)

    start_time = time.time()

    logging.info("Job started")

    version = "unknown"

    try:
        # Load config
        config = load_config(args.config)

        seed = config["seed"]
        window = config["window"]
        version = config["version"]

        np.random.seed(seed)

        logging.info(
            f"Config loaded and validated | seed={seed}, window={window}, version={version}"
        )

        # Load dataset
        df = load_dataset(args.input)

        logging.info(f"Rows loaded: {len(df)}")

        # Process data
        signals = process_data(df, window)

        signal_rate = float(signals.mean())

        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": version,
            "rows_processed": int(len(df)),
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        write_metrics(args.output, metrics)

        logging.info(f"Metrics summary: {metrics}")
        logging.info("Job completed successfully")

        print(json.dumps(metrics, indent=2))

        sys.exit(0)

    except Exception as e:
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(e)
        }

        write_metrics(args.output, error_metrics)

        logging.exception("Job failed")

        print(json.dumps(error_metrics, indent=2))

        sys.exit(1)

if __name__ == "__main__":
    main()