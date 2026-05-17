from flask import Flask, request, jsonify, redirect, url_for, render_template, flash, session
from flask_cors import CORS
import pandas as pd
import numpy as np
import os
import logging
import sqlite3
import json
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

# PyTorch imports - optional, app works without it
try:
    import torch
    import torch.nn as nn
    from torchvision import transforms, models
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    # Create mock classes for when PyTorch is not available
    class MockModel:
        def __init__(self):
            pass

        def eval(self):
            pass

        def load_state_dict(self, *args, **kwargs):
            pass

    class MockTransform:
        def __call__(self, img):
            return img

    torch = None
    nn = None
    transforms = type("obj", (object,), {"Compose": lambda x: MockTransform()})()
    models = type("obj", (object,), {"resnet18": lambda **kwargs: MockModel()})()

from PIL import Image

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get(
    "SECRET_KEY", "agroally_secret_key_2024_change_in_production"
)
CORS(app)  # Enable CORS for all routes

# Add custom Jinja2 globals and filters
app.jinja_env.globals.update(zip=zip)

# Database configuration
app.config["DATABASE"] = os.path.join(app.instance_path, "users.db")
app.config["UPLOAD_FOLDER"] = os.path.join("static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# Ensure directories exist
os.makedirs(app.instance_path, exist_ok=True)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


def init_db() -> None:
    """Initialize SQLite database with users and history tables."""

    conn = sqlite3.connect(app.config["DATABASE"])
    c = conn.cursor()
    c.execute(
        """CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  email TEXT UNIQUE NOT NULL)"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS history
             (id INTEGER PRIMARY KEY AUTOINCREMENT,
              user_id INTEGER NOT NULL,
              feature TEXT NOT NULL,
              input_data TEXT NOT NULL,
              result_data TEXT NOT NULL,
              timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
              FOREIGN KEY (user_id) REFERENCES users(id))"""
    )
    conn.commit()
    conn.close()


init_db()

# Dictionary to store SI unit information for each attribute
unit_info = {
    "N": "kg/ha",
    "P": "kg/ha",
    "K": "kg/ha",
    "temperature": "°C",
    "humidity": "%",
    "ph": "pH (1-14)",
    "rainfall": "mm",
}

# Dictionary to map English crop names to Hindi names
crop_name_mapping = {
    "rice": "चावल",
    "maize": "मक्का",
    "chickpea": "चना",
    "kidneybeans": "राजमा",
    "pigeonpeas": "तूर दाल",
    "mothbeans": "मोत दाल",
    "mungbean": "मूंग",
    "blackgram": "काला चना",
    "lentil": "दाल",
    "pomegranate": "अनार",
    "banana": "केला",
    "mango": "आम",
    "grapes": "अंगूर",
    "watermelon": "तरबूज",
    "muskmelon": "खरबूजा",
    "apple": "सेब",
    "orange": "संतरा",
    "papaya": "पपीता",
    "coconut": "नारियल",
    "cotton": "रुई",
    "jute": "जूट",
    "coffee": "कॉफी",
    "wheat": "गेहूं",
    "sugarcane": "गन्ना",
    "corn": "भुट्टा",
    "groundnut": "मूँगफली",
    "tea": "चाय",
    "rubber": "रबड़",
    "turmeric": "हल्दी",
    "pepper": "काली मिर्च",
    "tomato": "टमाटर",
}

# Reverse mapping from Hindi to English
hindi_to_english = {v: k for k, v in crop_name_mapping.items()}

# Load crop dataset
df = None
try:
    dataset_paths = [
        "Crop_dataset.csv",
        os.path.join(os.path.dirname(__file__), "Crop_dataset.csv"),
        os.path.join(os.getcwd(), "Crop_dataset.csv"),
    ]

    for path in dataset_paths:
        if os.path.exists(path):
            logger.info(f"Loading dataset from: {path}")
            df = pd.read_csv(path)
            logger.info(f"Successfully loaded dataset with {len(df)} rows")
            break

    if df is None:
        logger.error("Crop_dataset.csv not found in any expected location")
        df = pd.DataFrame(
            {
                "N": [90, 50, 100],
                "P": [42, 30, 50],
                "K": [43, 20, 50],
                "temperature": [20.9, 25, 30],
                "humidity": [82, 70, 80],
                "ph": [6.5, 7.0, 6.0],
                "rainfall": [202.9, 150, 300],
                "label": ["rice", "wheat", "maize"],
            }
        )
        logger.warning("Using fallback minimal dataset")
except Exception as e:  # pragma: no cover - defensive
    logger.error(f"Error loading dataset: {str(e)}")
    df = pd.DataFrame(
        {
            "N": [90, 50, 100],
            "P": [42, 30, 50],
            "K": [43, 20, 50],
            "temperature": [20.9, 25, 30],
            "humidity": [82, 70, 80],
            "ph": [6.5, 7.0, 6.0],
            "rainfall": [202.9, 150, 300],
            "label": ["rice", "wheat", "maize"],
        }
    )
    logger.warning("Using fallback dataset due to error")


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# Define disease prediction models
if TORCH_AVAILABLE:

    class PlantDiseaseModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = models.resnet18(pretrained=True)
            num_features = self.base_model.fc.in_features
            self.base_model.fc = nn.Sequential(
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, 1),
                nn.Sigmoid(),
            )

        def forward(self, x):  # type: ignore[override]
            return self.base_model(x)

else:
    PlantDiseaseModel = MockModel


# Load models (mock for now, can be replaced with actual trained models)
models_dict: dict[str, object | None] = {"leaf": None, "fruit": None, "root": None}

if TORCH_AVAILABLE:
    try:
        model_paths = {
            "leaf": "models/leaf_disease_model.pth",
            "fruit": "models/fruit_disease_model.pth",
            "root": "models/root_disease_model.pth",
        }
        for model_type, model_path in model_paths.items():
            if os.path.exists(model_path):
                model = PlantDiseaseModel()
                model.load_state_dict(
                    torch.load(model_path, map_location=torch.device("cpu"))
                )
                model.eval()
                models_dict[model_type] = model
                logger.info(f"Loaded {model_type} disease model")
    except Exception as e:  # pragma: no cover - defensive
        logger.warning(
            f"Could not load disease models: {str(e)}. Using mock predictions."
        )

# Define image transformations
if TORCH_AVAILABLE:
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
else:
    transform = MockTransform()


def euclidean_distance(x1: np.ndarray, x2: np.ndarray) -> float:
    return float(np.linalg.norm(x1 - x2))


def find_closest_row(input_values: np.ndarray, dataset: pd.DataFrame) -> pd.Series:
    try:
        if dataset is None or len(dataset) == 0:
            logger.error("Dataset is empty or None")
            raise ValueError("Dataset is not available")

        numeric_cols = dataset.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < len(input_values):
            logger.error(
                "Dataset has %s numeric columns, but %s values provided",
                len(numeric_cols),
                len(input_values),
            )
            raise ValueError("Dataset structure mismatch")

        distances = dataset[numeric_cols].apply(
            lambda row: euclidean_distance(input_values, row), axis=1
        )
        closest_index = distances.idxmin()
        closest_row = dataset.loc[closest_index]
        return closest_row
    except Exception as e:  # pragma: no cover - defensive
        logger.error(f"Error in find_closest_row: {str(e)}")
        raise


def get_crop_recommendations(input_values: list[float]) -> dict:
    try:
        logger.info("Calculating crop recommendation")
        logger.debug(f"Input values: {input_values}")

        closest_row = find_closest_row(np.array(input_values), df)
        closest_crop = closest_row["label"]
        hindi_name = crop_name_mapping.get(closest_crop, "Unknown")

        logger.info(f"Recommended crop: {closest_crop} ({hindi_name})")

        return {
            "recommended_crop": closest_crop,
            "hindi_name": hindi_name,
            "details": closest_row.to_dict(),
        }
    except Exception as e:  # pragma: no cover - defensive
        logger.error(f"Error in get_crop_recommendations: {str(e)}")
        raise


def get_crop_requirements(crop_name: str, input_values: list[float]) -> dict:
    try:
        logger.info("Calculating crop requirements")
        logger.debug(f"Dataset loaded with {len(df)} rows")

        crop_name = crop_name.lower().strip()
        logger.debug(f"Looking for crop (lowercase): {crop_name}")

        crop_data = df[df["label"].str.lower() == crop_name]

        if crop_data.empty:
            crop_name_english = crop_name_mapping.get(crop_name, None)
            crop_name_hindi = hindi_to_english.get(crop_name, None)
            logger.debug(
                "Crop name mapping - English: %s, Hindi: %s",
                crop_name_english,
                crop_name_hindi,
            )

            if crop_name_english or crop_name_hindi:
                selected_crop = crop_name_english if crop_name_english else crop_name_hindi
                crop_data = df[df["label"].str.lower() == selected_crop.lower()]

        if crop_data.empty:
            all_crops = df["label"].unique()
            logger.debug(f"Available crops in dataset: {all_crops}")
            logger.warning(f"No exact match found for crop: {crop_name}")
            return {
                "error": f"No data available for crop: {crop_name}. Available crops: {', '.join(sorted(set(df['label'].str.lower())))}"
            }

        logger.debug(f"Found {len(crop_data)} rows for crop")

        attributes = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        avg_values = crop_data[attributes].mean().values
        adjustments = avg_values - np.array(input_values)

        requirements = []
        for attr, adjustment in zip(attributes, adjustments):
            current_value = input_values[attributes.index(attr)]
            required_value = avg_values[attributes.index(attr)]

            requirements.append(
                {
                    "parameter": attr,
                    "current_value": float(current_value),
                    "required_value": float(required_value),
                    "adjustment": float(adjustment),
                    "unit": unit_info[attr],
                }
            )

        actual_crop_name = crop_data["label"].iloc[0]
        logger.info(f"Requirements calculated for {actual_crop_name}")
        return {
            "crop": actual_crop_name,
            "hindi_name": crop_name_mapping.get(actual_crop_name.lower(), "Unknown"),
            "requirements": requirements,
        }
    except Exception as e:  # pragma: no cover - defensive
        logger.error(f"Error in get_crop_requirements: {str(e)}")
        raise


def save_history(user_id: int, feature: str, input_data: dict, result_data: dict) -> None:
    try:
        conn = sqlite3.connect(app.config["DATABASE"])
        c = conn.cursor()
        c.execute(
            """INSERT INTO history (user_id, feature, input_data, result_data)
                     VALUES (?, ?, ?, ?)""",
            (user_id, feature, json.dumps(input_data), json.dumps(result_data)),
        )
        conn.commit()
        conn.close()
    except Exception as e:  # pragma: no cover - defensive
        logger.error(f"Error saving history: {str(e)}")


@app.errorhandler(404)
def not_found_error(error):  # pragma: no cover - simple template
    return render_template("404.html"), 404


@app.errorhandler(500)
def internal_error(error):  # pragma: no cover - simple template
    return render_template("500.html"), 500


@app.route("/")
def home():
    if "username" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect(app.config["DATABASE"])
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = c.fetchone()
        conn.close()

        if user and check_password_hash(user[2], password):
            session["username"] = username
            flash("Login successful!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password", "danger")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        email = request.form.get("email", "").strip()

        if not username or not password or not email:
            flash("All fields are required", "danger")
            return render_template("register.html")

        if len(username) < 3:
            flash("Username must be at least 3 characters long", "danger")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters long", "danger")
            return render_template("register.html")

        conn = sqlite3.connect(app.config["DATABASE"])
        c = conn.cursor()
        try:
            c.execute(
                "INSERT INTO users (username, password, email) VALUES (?, ?, ?)",
                (username, generate_password_hash(password), email),
            )
            conn.commit()
            session["username"] = username
            flash("Registration successful! Welcome to AgroAlly.", "success")
            return redirect(url_for("dashboard"))
        except sqlite3.IntegrityError:
            flash("Username or email already exists", "danger")
        except Exception as e:  # pragma: no cover - defensive
            logger.error(f"Registration error: {str(e)}")
            flash("An error occurred during registration. Please try again.", "danger")
        finally:
            conn.close()
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.pop("username", None)
    flash("You have been logged out", "info")
    return redirect(url_for("login"))


@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("login"))

    conn = sqlite3.connect(app.config["DATABASE"])
    c = conn.cursor()
    c.execute("SELECT id FROM users WHERE username = ?", (session["username"],))
    user_result = c.fetchone()

    stats = {"crop_count": 0, "soil_count": 0, "disease_count": 0}
    if user_result:
        user_id = user_result[0]
        c.execute(
            "SELECT feature, COUNT(*) FROM history WHERE user_id = ? GROUP BY feature",
            (user_id,),
        )
        for feature, count in c.fetchall():
            if feature == "crop_recommendation":
                stats["crop_count"] = count
            elif feature == "soil_analysis":
                stats["soil_count"] = count
            elif feature == "disease_analysis":
                stats["disease_count"] = count
    conn.close()

    return render_template("dashboard.html", stats=stats)


@app.route("/api/recommend", methods=["POST"])
def recommend_crop():
    try:
        data = request.get_json()
        logger.debug(f"Received recommendation request: {data}")

        required_fields = [
            "N",
            "P",
            "K",
            "temperature",
            "humidity",
            "ph",
            "rainfall",
        ]
        for field in required_fields:
            if field not in data:
                logger.error(f"Missing required field: {field}")
                return jsonify({"error": f"Missing required field: {field}"}), 400

        input_values = [
            float(data["N"]),
            float(data["P"]),
            float(data["K"]),
            float(data["temperature"]),
            float(data["humidity"]),
            float(data["ph"]),
            float(data["rainfall"]),
        ]

        if not (1 <= input_values[5] <= 14):
            logger.error(f"Invalid pH value: {input_values[5]}")
            return jsonify({"error": "pH value must be between 1 and 14"}), 400

        result = get_crop_recommendations(input_values)
        return jsonify(result)

    except ValueError as e:
        logger.error(f"Value error in recommend_crop: {str(e)}")
        return jsonify(
            {
                "error": "Invalid input values. Please ensure all fields are numbers.",
            }
        ), 400
    except Exception as e:  # pragma: no cover - defensive
        logger.error(f"Error in recommend_crop: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/crop-requirements", methods=["POST"])
def crop_requirements():
    try:
        data = request.get_json()
        logger.debug(f"Received requirements request with data: {data}")

        required_fields = [
            "crop_name",
            "N",
            "P",
            "K",
            "temperature",
            "humidity",
            "ph",
            "rainfall",
        ]
        for field in required_fields:
            if field not in data:
                logger.error(f"Missing required field: {field}")
                return jsonify({"error": f"Missing required field: {field}"}), 400

        crop_name = data["crop_name"]
        logger.debug(f"Processing request for crop: {crop_name}")

        input_values = [
            float(data["N"]),
            float(data["P"]),
            float(data["K"]),
            float(data["temperature"]),
            float(data["humidity"]),
            float(data["ph"]),
            float(data["rainfall"]),
        ]
        logger.debug(f"Input values: {input_values}")

        if not (1 <= input_values[5] <= 14):
            logger.error(f"Invalid pH value: {input_values[5]}")
            return jsonify({"error": "pH value must be between 1 and 14"}), 400

        result = get_crop_requirements(crop_name, input_values)
        logger.debug(f"Requirements result: {result}")
        return jsonify(result)

    except ValueError as e:
        logger.error(f"Value error in crop_requirements: {str(e)}")
        return jsonify(
            {
                "error": "Invalid input values. Please ensure all fields are numbers.",
            }
        ), 400
    except Exception as e:  # pragma: no cover - defensive
        logger.error(f"Error in crop_requirements: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route("/crop_recommendation", methods=["GET", "POST"])
def crop_recommendation():
    if "username" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        try:
            if df is None or len(df) == 0:
                flash(
                    "Error: Dataset not available. Please contact administrator.",
                    "danger",
                )
                logger.error("Dataset not available for crop recommendation")
                return redirect(url_for("crop_recommendation"))

            input_values: list[float] = []
            attributes = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

            for attr in attributes:
                value = float(request.form[attr])
                if attr == "ph" and not (1 <= value <= 14):
                    flash("Error: pH value must be between 1 and 14.", "danger")
                    return redirect(url_for("crop_recommendation"))
                input_values.append(value)

            closest_row = find_closest_row(np.array(input_values), df)
            closest_crop = closest_row["label"]
            hindi_name = crop_name_mapping.get(closest_crop, "Unknown")

            conn = sqlite3.connect(app.config["DATABASE"])
            c = conn.cursor()
            c.execute("SELECT id FROM users WHERE username = ?", (session["username"],))
            user_id = c.fetchone()[0]
            conn.close()
            input_data = dict(zip(attributes, input_values))
            result_data = {
                "recommended_crop": closest_crop,
                "hindi_name": hindi_name,
            }
            save_history(user_id, "crop_recommendation", input_data, result_data)

            return render_template(
                "crop_result.html",
                crop=closest_crop,
                hindi_name=hindi_name,
                input_values=input_values,
                attributes=attributes,
                unit_info=unit_info,
            )

        except ValueError:
            flash("Error: Please enter valid numbers for all fields.", "danger")
            return redirect(url_for("crop_recommendation"))

    return render_template("crop_recommendation.html", unit_info=unit_info)


@app.route("/soil_analysis", methods=["GET", "POST"])
def soil_analysis():
    if "username" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        try:
            crop_name = request.form["crop_name"].strip().lower()
            input_values: list[float] = []
            attributes = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

            for attr in attributes:
                value = float(request.form[attr])
                if attr == "ph" and not (1 <= value <= 14):
                    flash("Error: pH value must be between 1 and 14.", "danger")
                    return redirect(url_for("soil_analysis"))
                input_values.append(value)

            crop_data = df[df["label"].str.lower() == crop_name]
            if crop_data.empty:
                crop_name_english = crop_name_mapping.get(crop_name, None)
                crop_name_hindi = hindi_to_english.get(crop_name, None)
                if crop_name_english or crop_name_hindi:
                    selected_crop = crop_name_english if crop_name_english else crop_name_hindi
                    crop_data = df[df["label"].str.lower() == selected_crop.lower()]

            if crop_data.empty:
                flash(f"Crop \"{crop_name}\" not found in our database.", "danger")
                return redirect(url_for("soil_analysis"))

            optimal_params = {
                "N": crop_data["N"].mean(),
                "P": crop_data["P"].mean(),
                "K": crop_data["K"].mean(),
                "temperature": crop_data["temperature"].mean(),
                "humidity": crop_data["humidity"].mean(),
                "ph": crop_data["ph"].mean(),
                "rainfall": crop_data["rainfall"].mean(),
            }

            analysis_results: dict[str, dict] = {}
            fertilizer_recommendations: list[dict] = []

            n_diff = optimal_params["N"] - input_values[0]
            if n_diff > 0:
                analysis_results["N"] = {
                    "status": "Deficient",
                    "current": input_values[0],
                    "optimal": optimal_params["N"],
                    "unit": unit_info["N"],
                }
                urea_amount = n_diff * 2.17
                fertilizer_recommendations.append(
                    {
                        "name": "Urea",
                        "amount": f"{urea_amount:.1f} kg/acre",
                        "timing": "Apply in 2-3 split doses during crop growth",
                    }
                )
            else:
                analysis_results["N"] = {
                    "status": "Sufficient",
                    "current": input_values[0],
                    "optimal": optimal_params["N"],
                    "unit": unit_info["N"],
                }

            p_diff = optimal_params["P"] - input_values[1]
            if p_diff > 0:
                analysis_results["P"] = {
                    "status": "Deficient",
                    "current": input_values[1],
                    "optimal": optimal_params["P"],
                    "unit": unit_info["P"],
                }
                dap_amount = (p_diff * 2.17) / 0.46
                fertilizer_recommendations.append(
                    {
                        "name": "DAP (Diammonium Phosphate)",
                        "amount": f"{dap_amount:.1f} kg/acre",
                        "timing": "Apply as basal dose before sowing",
                    }
                )
            else:
                analysis_results["P"] = {
                    "status": "Sufficient",
                    "current": input_values[1],
                    "optimal": optimal_params["P"],
                    "unit": unit_info["P"],
                }

            k_diff = optimal_params["K"] - input_values[2]
            if k_diff > 0:
                analysis_results["K"] = {
                    "status": "Deficient",
                    "current": input_values[2],
                    "optimal": optimal_params["K"],
                    "unit": unit_info["K"],
                }
                mop_amount = (k_diff * 2.17) / 0.6
                fertilizer_recommendations.append(
                    {
                        "name": "MOP (Muriate of Potash)",
                        "amount": f"{mop_amount:.1f} kg/acre",
                        "timing": "Apply as basal dose before sowing",
                    }
                )
            else:
                analysis_results["K"] = {
                    "status": "Sufficient",
                    "current": input_values[2],
                    "optimal": optimal_params["K"],
                    "unit": unit_info["K"],
                }

            analysis_results["temperature"] = {
                "status": "Optimal"
                if abs(input_values[3] - optimal_params["temperature"]) <= 5
                else "Needs attention",
                "current": input_values[3],
                "optimal": optimal_params["temperature"],
                "unit": unit_info["temperature"],
            }

            analysis_results["humidity"] = {
                "status": "Optimal"
                if abs(input_values[4] - optimal_params["humidity"]) <= 10
                else "Needs attention",
                "current": input_values[4],
                "optimal": optimal_params["humidity"],
                "unit": unit_info["humidity"],
            }

            analysis_results["ph"] = {
                "status": "Optimal" if 6 <= input_values[5] <= 7 else "Needs attention",
                "current": input_values[5],
                "optimal": optimal_params["ph"],
                "unit": unit_info["ph"],
            }

            analysis_results["rainfall"] = {
                "status": "Optimal"
                if abs(input_values[6] - optimal_params["rainfall"]) <= 50
                else "Needs attention",
                "current": input_values[6],
                "optimal": optimal_params["rainfall"],
                "unit": unit_info["rainfall"],
            }

            general_recommendations: list[str] = []
            if input_values[5] < 6:
                general_recommendations.append("Apply lime to increase soil pH")
            elif input_values[5] > 7:
                general_recommendations.append("Apply sulfur to decrease soil pH")

            conn = sqlite3.connect(app.config["DATABASE"])
            c = conn.cursor()
            c.execute("SELECT id FROM users WHERE username = ?", (session["username"],))
            user_id = c.fetchone()[0]
            conn.close()
            input_data = {
                "crop_name": crop_name,
                "soil_parameters": dict(zip(attributes, input_values)),
            }
            result_data = {
                "analysis_results": analysis_results,
                "fertilizer_recommendations": fertilizer_recommendations,
                "general_recommendations": general_recommendations,
            }
            save_history(user_id, "soil_analysis", input_data, result_data)

            return render_template(
                "soil_analysis_result.html",
                crop_name=crop_name,
                analysis_results=analysis_results,
                fertilizer_recommendations=fertilizer_recommendations,
                general_recommendations=general_recommendations,
                unit_info=unit_info,
            )

        except ValueError:
            flash("Error: Please enter valid numbers for all fields.", "danger")
            return redirect(url_for("soil_analysis"))

    return render_template("soil_analysis.html", unit_info=unit_info)


@app.route("/grow_crop", methods=["GET", "POST"])
def grow_crop():
    if "username" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        try:
            crop_name = request.form["crop_name"].strip().lower()
            logger.debug(f"Processing request for crop: {crop_name}")

            soil_params = {
                "N": float(request.form["N"]),
                "P": float(request.form["P"]),
                "K": float(request.form["K"]),
                "temperature": float(request.form["temperature"]),
                "humidity": float(request.form["humidity"]),
                "ph": float(request.form["ph"]),
                "rainfall": float(request.form["rainfall"]),
            }

            if not (1 <= soil_params["ph"] <= 14):
                flash("Error: pH value must be between 1 and 14.", "danger")
                return redirect(url_for("grow_crop"))

            if df is None or len(df) == 0:
                flash(
                    "Error: Dataset not available. Please contact administrator.",
                    "danger",
                )
                return redirect(url_for("grow_crop"))

            crop_data = df[df["label"].str.lower() == crop_name]

            if crop_data.empty:
                crop_name_english = crop_name_mapping.get(crop_name, None)
                crop_name_hindi = hindi_to_english.get(crop_name, None)
                if crop_name_english or crop_name_hindi:
                    selected_crop = crop_name_english if crop_name_english else crop_name_hindi
                    crop_data = df[df["label"].str.lower() == selected_crop.lower()]

            if crop_data.empty:
                flash(f"Crop \"{crop_name}\" not found in our database.", "error")
                return redirect(url_for("grow_crop"))

            optimal_params = {
                "N": crop_data["N"].mean(),
                "P": crop_data["P"].mean(),
                "K": crop_data["K"].mean(),
                "temperature": crop_data["temperature"].mean(),
                "humidity": crop_data["humidity"].mean(),
                "ph": crop_data["ph"].mean(),
                "rainfall": crop_data["rainfall"].mean(),
            }

            recommendations: list[str] = []
            for param in soil_params:
                current = soil_params[param]
                optimal = optimal_params[param]
                diff = optimal - current

                if abs(diff) > 0.1:
                    if diff > 0:
                        recommendations.append(
                            f"Increase {param} by {abs(diff):.1f} {unit_info[param]}"
                        )
                    else:
                        recommendations.append(
                            f"Decrease {param} by {abs(diff):.1f} {unit_info[param]}"
                        )

            if not recommendations:
                recommendations.append(
                    "Your soil parameters are already optimal for growing this crop!"
                )

            recommendations.append(
                f"Maintain soil pH between {optimal_params['ph']:.1f} and {optimal_params['ph'] + 0.5:.1f}"
            )
            recommendations.append(
                f"Keep temperature around {optimal_params['temperature']:.1f}°C"
            )
            recommendations.append(
                f"Maintain humidity levels between {optimal_params['humidity']:.1f}%"
            )

            return render_template(
                "crop_recommendations.html",
                crop_name=crop_name,
                soil_params=soil_params,
                optimal_params=optimal_params,
                unit_info=unit_info,
                recommendations=recommendations,
            )

        except Exception as e:  # pragma: no cover - defensive
            logger.error(f"Error in grow_crop route: {str(e)}")
            flash(f"Error processing your request: {str(e)}", "error")
            return redirect(url_for("grow_crop"))

    return render_template("grow_crop.html", unit_info=unit_info)


@app.route("/disease_analysis")
def disease_analysis():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("disease_analysis.html")


@app.route("/analyze_disease", methods=["POST"])
def analyze_disease():
    if "username" not in session:
        return redirect(url_for("login"))

    if "plantImage" not in request.files:
        flash("No image file uploaded", "danger")
        return redirect(url_for("disease_analysis"))

    file = request.files["plantImage"]
    plant_type = request.form.get("plantType")
    disease_type = request.form.get("diseaseType", "leaf")  # leaf, fruit, or root

    if file.filename == "":
        flash("No file selected. Please choose an image file.", "danger")
        return redirect(url_for("disease_analysis"))

    if file and allowed_file(file.filename):
        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        disease_detected = False
        confidence = 0.0
        disease_name = "None"

        model_to_use = models_dict.get(disease_type)

        if model_to_use and TORCH_AVAILABLE:
            try:
                image = Image.open(filepath).convert("RGB")
                image_tensor = transform(image).unsqueeze(0)

                with torch.no_grad():  # type: ignore[union-attr]
                    output = model_to_use(image_tensor)  # type: ignore[operator]
                    probability = float(output.item())  # type: ignore[call-arg]
                    disease_detected = probability > 0.5
                    confidence = (
                        probability * 100
                        if disease_detected
                        else (1 - probability) * 100
                    )
            except Exception as e:  # pragma: no cover - defensive
                logger.error(f"Error during prediction: {str(e)}")
                disease_detected = True
                confidence = 85.5
        else:
            disease_detected = True
            if disease_type == "leaf":
                disease_name = "Leaf Blight"
                confidence = 85.5
            elif disease_type == "fruit":
                disease_name = "Fruit Rot"
                confidence = 78.3
            elif disease_type == "root":
                disease_name = "Root Rot"
                confidence = 82.1
            else:
                disease_name = "Plant Disease"
                confidence = 80.0

        treatments = {
            "leaf": {
                "tomato": "Apply copper-based fungicide and remove affected leaves. Ensure proper spacing for air circulation.",
                "potato": "Use mancozeb fungicide and improve drainage. Practice crop rotation.",
                "corn": "Apply appropriate fungicide and maintain proper spacing between plants.",
                "rice": "Use recommended fungicide and maintain proper water level. Remove infected plants.",
                "wheat": "Apply fungicide and ensure proper crop rotation. Monitor humidity levels.",
                "other": "Consult local agricultural extension for specific leaf disease treatment.",
            },
            "fruit": {
                "tomato": "Remove affected fruits immediately. Apply fungicide and ensure proper support for plants.",
                "potato": "Harvest early if possible. Apply appropriate fungicide and improve storage conditions.",
                "corn": "Remove affected ears. Apply fungicide and ensure proper spacing.",
                "rice": "Not applicable for rice fruit diseases.",
                "wheat": "Apply fungicide during flowering stage. Monitor weather conditions.",
                "other": "Consult local agricultural extension for specific fruit disease treatment.",
            },
            "root": {
                "tomato": "Improve soil drainage. Apply fungicide to soil. Practice crop rotation.",
                "potato": "Improve drainage and avoid waterlogging. Apply soil fungicide. Use resistant varieties.",
                "corn": "Improve soil drainage. Apply appropriate soil fungicide. Practice crop rotation.",
                "rice": "Maintain proper water level. Apply appropriate fungicide. Use resistant varieties.",
                "wheat": "Improve soil drainage. Apply soil fungicide. Practice crop rotation.",
                "other": "Consult local agricultural extension for specific root disease treatment.",
            },
        }

        treatment = treatments.get(disease_type, {}).get(
            plant_type, "Consult local agricultural extension for treatment"
        )

        if not disease_detected:
            disease_name = "None"
            treatment = "No disease detected. Continue monitoring your plants regularly."

        conn = sqlite3.connect(app.config["DATABASE"])
        c = conn.cursor()
        c.execute("SELECT id FROM users WHERE username = ?", (session["username"],))
        user_id = c.fetchone()[0]
        conn.close()
        input_data = {
            "plant_type": plant_type,
            "disease_type": disease_type,
            "image_filename": filename,
        }
        result_data = {
            "disease_detected": disease_detected,
            "disease_name": disease_name,
            "confidence": confidence,
            "treatment": treatment,
        }
        save_history(user_id, "disease_analysis", input_data, result_data)

        return render_template(
            "disease_result.html",
            image_path=url_for("static", filename=f"uploads/{filename}"),
            disease_detected=disease_detected,
            disease_name=disease_name,
            confidence=confidence,
            treatment=treatment,
            disease_type=disease_type,
            plant_type=plant_type,
        )

    flash("Invalid file type. Please upload a PNG, JPG, or JPEG image.", "danger")
    return redirect(url_for("disease_analysis"))


@app.route("/history")
def view_history():
    if "username" not in session:
        return redirect(url_for("login"))
    conn = sqlite3.connect(app.config["DATABASE"])
    c = conn.cursor()
    c.execute(
        """SELECT h.id, h.feature, h.input_data, h.result_data, h.timestamp
                 FROM history h
                 JOIN users u ON h.user_id = u.id
                 WHERE u.username = ?
                 ORDER BY h.timestamp DESC""",
        (session["username"],),
    )
    history_entries = c.fetchall()
    conn.close()

    processed_entries = []
    for entry in history_entries:
        entry_id, feature, input_data, result_data, timestamp = entry
        try:
            input_parsed = (
                json.loads(input_data) if isinstance(input_data, str) else input_data
            )
        except (json.JSONDecodeError, TypeError):
            input_parsed = input_data

        try:
            result_parsed = (
                json.loads(result_data) if isinstance(result_data, str) else result_data
            )
        except (json.JSONDecodeError, TypeError):
            result_parsed = result_data

        processed_entries.append(
            {
                "id": entry_id,
                "feature": feature,
                "input_data": input_parsed,
                "result_data": result_parsed,
                "timestamp": timestamp,
            }
        )
    return render_template("view_history.html", history_entries=processed_entries)


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        flash("Thank you for contacting us! We will get back to you soon.", "success")
        return redirect(url_for("contact"))
    return render_template("contact.html")


reviews_data: list[dict] = []


@app.route("/reviews", methods=["GET", "POST"])
def reviews():
    global reviews_data
    if request.method == "POST":
        rating = int(request.form["rating"])
        comment = request.form["comment"]
        username = session.get("username", "Anonymous")
        reviews_data.insert(
            0,
            {
                "username": username,
                "rating": rating,
                "comment": comment,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            },
        )
        flash("Thank you for your review!", "success")
        return redirect(url_for("reviews"))
    return render_template("reviews.html", reviews=reviews_data)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_ENV") != "production"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
