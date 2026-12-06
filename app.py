
from flask import Flask, render_template, jsonify
from datetime import datetime
import random

app = Flask(__name__)


def generate_sensor_data():
    """
    Simulated sensor data for dashboard development.
    Replace this with ESP32 data when hardware is ready.
    """

    vibration_x = round(random.uniform(1.0, 3.0), 2)
    vibration_y = round(random.uniform(1.0, 3.0), 2)
    vibration_z = round(random.uniform(1.5, 4.0), 2)

    temperature = round(random.uniform(30.0, 45.0), 1)

    # Demo-only status limits.
    # These are not validated fault thresholds.
    if vibration_z > 3.5 or temperature > 42:
        status = "Warning"
    else:
        status = "Normal"

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "vibration_x": vibration_x,
        "vibration_y": vibration_y,
        "vibration_z": vibration_z,
        "temperature": temperature,
        "status": status,
        "data_mode": "SIMULATED"
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    data = generate_sensor_data()
    return jsonify(data)


@app.route("/api/health")
def health_check():
    return jsonify({
        "backend": "running",
        "message": "Pump monitoring backend is working"
    })


if __name__ == "__main__":
    app.run(debug=True)
