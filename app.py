from flask import Flask, render_template, request
import numpy as np
import joblib
import tensorflow as tf

app = Flask(__name__)

# Load model & scaler
model = tf.keras.models.load_model("nn_model.keras")
scaler = joblib.load("scaler.joblib")

FEATURE_NAMES = [
    'scheduling_class', 'collection_type', 'priority',
    'vertical_scaling', 'scheduler', 'assigned_memory',
    'page_cache_memory', 'cycles_per_instruction',
    'memory_accesses_per_instruction', 'runtime',
    'resource_request_cpus', 'resource_request_memory',
    'average_usage_cpus', 'average_usage_memory',
    'maximum_usage_cpus', 'maximum_usage_memory'
]

# Categorical feature mapping
CATEGORICAL_FEATURES = {
    'scheduler': [0, 1],
    'vertical_scaling': [1, 2, 3],
    'collection_type': [0, 1],
    'scheduling_class': [0, 1, 2, 3]
}

@app.route("/")
def home():
    return render_template(
        "index.html",
        features=FEATURE_NAMES,
        categorical_features=CATEGORICAL_FEATURES
    )

@app.route("/predict", methods=["POST"])
def predict():
    form = request.form

    input_values = []
    for feature in FEATURE_NAMES:
        input_values.append(float(form[feature]))

    X = np.array(input_values).reshape(1, -1)
    X_scaled = scaler.transform(X)

    prob = model.predict(X_scaled)[0][0]
    prediction = "FAILURE" if prob >= 0.5 else "SUCCESS"

    return render_template(
        "index.html",
        features=FEATURE_NAMES,
        categorical_features=CATEGORICAL_FEATURES,
        prediction=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)