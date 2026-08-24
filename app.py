"""Flask API for training, predicting, logging, and monitoring AAVAIL forecasts."""

from __future__ import annotations

import argparse
import os
import re

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from logger import ensure_log_dir
from model import MODEL_VERSION, MODEL_VERSION_NOTE, model_load, model_predict, model_train

app = Flask(__name__)


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


@app.route("/")
def landing():
    return jsonify(
        {
            "service": "AAVAIL 30-day revenue forecast",
            "version": MODEL_VERSION,
            "note": MODEL_VERSION_NOTE,
            "endpoints": ["/predict", "/train", "/logs/<filename>", "/monitor"],
        }
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    query = payload.get("query", payload)
    test = payload.get("mode") == "test" or str(request.args.get("mode", "")).lower() == "test"

    country = query.get("country", request.args.get("country", "all"))
    year = query.get("year", request.args.get("year"))
    month = query.get("month", request.args.get("month"))
    day = query.get("day", request.args.get("day"))

    if year is None or month is None or day is None:
        return jsonify({"error": "year, month, and day are required"}), 400

    try:
        result = model_predict(country, year, month, day, test=test)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(_json_safe(result))


@app.route("/train", methods=["GET", "POST"])
def train():
    payload = request.get_json(silent=True) or {}
    test = payload.get("mode") == "test"
    data_dir = payload.get("data_dir")
    try:
        results = model_train(data_dir=data_dir, test=test)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"trained": True, "models": _json_safe(results)})


@app.route("/logs/<filename>", methods=["GET"])
def logs(filename):
    if not re.search(r"\.log$", filename):
        return jsonify({"error": f"file requested was not a log file: {filename}"}), 400
    log_dir = ensure_log_dir()
    path = os.path.join(log_dir, filename)
    if not os.path.exists(path):
        return jsonify({"error": f"log file not found: {filename}"}), 404
    return send_from_directory(log_dir, filename, as_attachment=True)


@app.route("/monitor", methods=["GET"])
def monitor():
    """Summarize recent prediction accuracy from production or test logs."""
    from monitor import summarize_performance

    test = str(request.args.get("mode", "")).lower() == "test"
    country = request.args.get("country", "all")
    try:
        summary = summarize_performance(country=country, test=test)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(_json_safe(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--debug", action="store_true")
    args = parser.parse_args()
    port = int(os.environ.get("PORT", 8080))
    if args.debug:
        app.run(debug=True, port=port)
    else:
        app.run(host="0.0.0.0", threaded=True, port=port)
