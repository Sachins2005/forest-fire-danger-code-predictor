from pathlib import Path
import pickle
import warnings

import numpy as np
from flask import Flask, render_template, request
from sklearn.exceptions import InconsistentVersionWarning


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

CLASS_OPTIONS = {"No Fire": 0, "Fire": 1}
REGION_OPTIONS = {"Region A": 0, "Region B": 1}

FIELD_ORDER = [
    "temperature",
    "rh",
    "ws",
    "rain",
    "ffmc",
    "dmc",
    "isi",
    "classes",
    "region",
]

FIELD_LABELS = {
    "temperature": "Temperature (C)",
    "rh": "Relative Humidity (%)",
    "ws": "Wind Speed (km/h)",
    "rain": "Rain (mm)",
    "ffmc": "FFMC",
    "dmc": "DMC",
    "isi": "ISI",
    "classes": "Historical Class",
    "region": "Region",
}

FIELD_HINTS = {
    "temperature": "Average air temperature at the time of sampling.",
    "rh": "Dry air usually increases fire danger.",
    "ws": "Higher wind speed can accelerate spread.",
    "rain": "Recent rain tends to suppress fire risk.",
    "ffmc": "Fine fuel moisture code; higher is drier.",
    "dmc": "Duff moisture code; higher values indicate drier deeper fuels.",
    "isi": "Initial spread index; reflects likely spread speed.",
}

FIELD_GROUPS = [
    {
        "title": "Weather Conditions",
        "description": "The live atmospheric inputs that shape ignition and spread.",
        "fields": ["temperature", "rh", "ws", "rain"],
    },
    {
        "title": "Fuel Indices",
        "description": "Derived fuel readings the model uses to estimate dryness.",
        "fields": ["ffmc", "dmc", "isi"],
    },
    {
        "title": "Context Tags",
        "description": "Categorical values that anchor the prediction in history and geography.",
        "fields": ["classes", "region"],
    },
]

PRESET_SCENARIOS = [
    {
        "id": "heatwave",
        "name": "Heatwave ridge",
        "description": "Hot, dry, windy conditions with elevated danger.",
        "values": {
            "temperature": "34",
            "rh": "22",
            "ws": "28",
            "rain": "0",
            "ffmc": "92",
            "dmc": "38",
            "isi": "18",
            "class_label": "Fire",
            "region_label": "Region B",
        },
    },
    {
        "id": "balanced",
        "name": "Balanced summer day",
        "description": "Moderate values for a typical mid-season reading.",
        "values": {
            "temperature": "27",
            "rh": "48",
            "ws": "14",
            "rain": "0.2",
            "ffmc": "84",
            "dmc": "15",
            "isi": "7",
            "class_label": "No Fire",
            "region_label": "Region A",
        },
    },
    {
        "id": "post-rain",
        "name": "Post-rain recovery",
        "description": "Cooler, wetter inputs that should lower the danger outlook.",
        "values": {
            "temperature": "19",
            "rh": "74",
            "ws": "8",
            "rain": "4.6",
            "ffmc": "69",
            "dmc": "9",
            "isi": "2",
            "class_label": "No Fire",
            "region_label": "Region A",
        },
    },
]

APP_METRICS = [
    {"value": "9", "label": "Inputs"},
    {"value": "1", "label": "Model output"},
    {"value": "3", "label": "Preset scenarios"},
]

RISK_BANDS = [
    (100, "Low", "Conditions look relatively controlled.", "Use this as a baseline reading and watch for change."),
    (200, "Moderate", "Dryness is building and the landscape is becoming sensitive.", "Check forecasts, smoke sources, and access routes."),
    (300, "High", "Fire weather is concerning and spread potential is elevated.", "Prepare for rapid change and avoid exposed ignition sources."),
    (float("inf"), "Extreme", "The model is signaling very dry, high-risk conditions.", "Treat this as a serious warning and escalate precautions immediately."),
]


def _load_pickle(model_path: Path):
    with model_path.open("rb") as model_file:
        return pickle.load(model_file)


def _load_artifacts() -> tuple:
    model_path = MODELS_DIR / "ridge.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"

    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError("Model artifacts are missing in models/.")

    return _load_pickle(model_path), _load_pickle(scaler_path)


app = Flask(__name__)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", InconsistentVersionWarning)
    try:
        RIDGE_MODEL, STANDARD_SCALER = _load_artifacts()
        MODEL_ERROR = None
    except Exception as exc:  # pragma: no cover
        RIDGE_MODEL = None
        STANDARD_SCALER = None
        MODEL_ERROR = str(exc)


def _parse_float(value: str, field: str, errors: list[str]) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        errors.append(f"{FIELD_LABELS[field]} must be a valid number.")
        return 0.0


def _interpret_dc(drought_code: float) -> dict[str, str]:
    for threshold, band, summary, guidance in RISK_BANDS:
        if drought_code < threshold:
            return {
                "band": band,
                "summary": summary,
                "guidance": guidance,
            }

    return {
        "band": "Unknown",
        "summary": "The prediction could not be categorized.",
        "guidance": "Review the input values and try again.",
    }


def _build_form_values(values: dict[str, str] | None = None) -> dict[str, str]:
    form_values = {
        "temperature": "25",
        "rh": "60",
        "ws": "15",
        "rain": "0",
        "ffmc": "85",
        "dmc": "10",
        "isi": "5",
        "class_label": "No Fire",
        "region_label": "Region A",
    }
    if values:
        form_values.update(values)
    return form_values


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    result_context = None
    errors: list[str] = []
    form_values = _build_form_values()

    if request.method == "POST":
        form_values = _build_form_values(
            {key: request.form.get(key, "").strip() for key in form_values}
        )

        class_label = form_values.get("class_label", "No Fire")
        region_label = form_values.get("region_label", "Region A")

        if class_label not in CLASS_OPTIONS:
            errors.append("Please select a valid class.")
        if region_label not in REGION_OPTIONS:
            errors.append("Please select a valid region.")

        if MODEL_ERROR:
            errors.append(f"Model load error: {MODEL_ERROR}")

        numeric_values = {
            "temperature": _parse_float(form_values["temperature"], "temperature", errors),
            "rh": _parse_float(form_values["rh"], "rh", errors),
            "ws": _parse_float(form_values["ws"], "ws", errors),
            "rain": _parse_float(form_values["rain"], "rain", errors),
            "ffmc": _parse_float(form_values["ffmc"], "ffmc", errors),
            "dmc": _parse_float(form_values["dmc"], "dmc", errors),
            "isi": _parse_float(form_values["isi"], "isi", errors),
            "classes": CLASS_OPTIONS.get(class_label, 0),
            "region": REGION_OPTIONS.get(region_label, 0),
        }

        if not errors:
            data = np.array([[numeric_values[field] for field in FIELD_ORDER]], dtype=float)
            scaled = STANDARD_SCALER.transform(data)
            prediction = RIDGE_MODEL.predict(scaled)
            result = round(float(prediction[0]), 2)
            result_context = _interpret_dc(result)

    return render_template(
        "index.html",
        class_options=list(CLASS_OPTIONS.keys()),
        region_options=list(REGION_OPTIONS.keys()),
        form_values=form_values,
        result=result,
        result_context=result_context,
        errors=errors,
        field_groups=FIELD_GROUPS,
        field_hints=FIELD_HINTS,
        presets=PRESET_SCENARIOS,
        app_metrics=APP_METRICS,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
