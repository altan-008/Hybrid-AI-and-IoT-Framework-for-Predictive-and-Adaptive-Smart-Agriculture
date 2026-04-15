# ===================== IMPORTS =====================
from flask import Flask, render_template, request, redirect, session, jsonify
import serial
import serial.tools.list_ports
import threading
import json
import joblib
import time

app = Flask(__name__)
app.secret_key = "smart_agri_secret"
# ===================== LOAD MODELS =====================
model_irrigation = joblib.load("irrigation_model.pkl")
model_time = joblib.load("time_model.pkl")
model_fert = joblib.load("fert_model.pkl")

le_crop = joblib.load("le_crop.pkl")
le_soil = joblib.load("le_soil.pkl")
le_fert = joblib.load("le_fert.pkl")

# ===================== SERIAL =====================
ser = None
serial_running = False

# ===================== GLOBAL DATA =====================
latest_data = {
    "moisture": 0,
    "temperature": 0,
    "humidity": 0
}

# ===================== SERIAL THREAD =====================
def read_serial():
    global ser, latest_data, serial_running

    buffer = ""

    while serial_running:
        try:
            if ser and ser.in_waiting:
                data = ser.read(ser.in_waiting).decode(errors='ignore')
                buffer += data

                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()

                    if line.startswith("{") and line.endswith("}"):
                        parsed = json.loads(line)

                        if "error" not in parsed:
                            latest_data = parsed
                            print("📡 Sensor:", latest_data)

        except Exception as e:
            print("❌ Serial Error:", e)
            break

# ===================== ROUTES =====================

# HOME
# ===================== HOME =====================
@app.route("/")
def home():
    return render_template("home.html")

# ===================== LOGIN =====================
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if request.form["username"] == "admin" and request.form["password"] == "admin":
            session["user"] = "admin"
            return redirect("/dashboard")
    return render_template("login.html")

# ===================== LOGOUT =====================
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# ===================== DASHBOARD =====================
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/login")
    return render_template("dashboard.html")

# -------------------- SERIAL --------------------

@app.route("/ports")
def ports():
    ports = serial.tools.list_ports.comports()
    return jsonify([p.device for p in ports])

@app.route("/connect", methods=["POST"])
def connect():
    global ser, serial_running

    port = request.json["port"]

    try:
        ser = serial.Serial(port, 115200, timeout=1)
        time.sleep(2)  # allow ESP reset

        serial_running = True
        threading.Thread(target=read_serial, daemon=True).start()

        return jsonify({"status": "connected"})

    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/disconnect", methods=["POST"])
def disconnect():
    global ser, serial_running

    try:
        serial_running = False

        if ser:
            ser.close()
            ser = None

        return jsonify({"status": "disconnected"})

    except Exception as e:
        return jsonify({"error": str(e)})

# -------------------- SENSOR DATA --------------------

@app.route("/data")
def data():
    return jsonify(latest_data)

# -------------------- DROPDOWN OPTIONS --------------------

@app.route("/options")
def options():
    return jsonify({
        "crops": list(le_crop.classes_),
        "soils": list(le_soil.classes_)
    })

# -------------------- AI PREDICTION --------------------

@app.route("/predict", methods=["POST"])
def predict():
    global ser

    try:
        data = request.json

        # Sensor values
        moisture = float(data["moisture"])
        temp = float(data["temperature"])
        hum = float(data["humidity"])

        # Manual inputs
        crop = data["crop"]
        soil = data["soil"]
        rainfall = float(data["rainfall"])

        # Encode inputs
        crop_enc = le_crop.transform([crop])[0]
        soil_enc = le_soil.transform([soil])[0]

        X = [[moisture, temp, hum, crop_enc, soil_enc, rainfall]]

        # Predictions
        irrigation = int(model_irrigation.predict(X)[0])
        duration = int(model_time.predict(X)[0])
        fert = model_fert.predict(X)[0]

        fertilizer = le_fert.inverse_transform([fert])[0]

        result = {
            "pump": irrigation,
            "duration": duration,
            "fertilizer": fertilizer
        }

        print("🤖 AI RESULT:", result)

        # ================= SEND TO ESP =================
        if ser and ser.is_open:
            command = f"PUMP:{irrigation},{duration}\n"
            ser.write(command.encode())
            print("📤 Sent to ESP:", command)

        return jsonify(result)

    except Exception as e:
        print("❌ Prediction Error:", e)
        return jsonify({"error": str(e)})

# -------------------- MANUAL PUMP CONTROL --------------------

@app.route("/manual_pump", methods=["POST"])
def manual_pump():
    global ser

    try:
        state = int(request.json["state"])
        duration = int(request.json["duration"])

        if ser and ser.is_open:
            cmd = f"PUMP:{state},{duration}\n"
            ser.write(cmd.encode())
            print("📤 Manual Command:", cmd)

        return jsonify({"status": "sent"})

    except Exception as e:
        return jsonify({"error": str(e)})

# -------------------- STATUS CHECK --------------------

@app.route("/status")
def status():
    return jsonify({
        "serial_connected": ser is not None and ser.is_open,
        "latest_data": latest_data
    })

# ===================== RUN =====================
if __name__ == "__main__":
    app.run(debug=True)