# train_nn.py

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras import regularizers
from tensorflow.keras.callbacks import EarlyStopping


# 1. Load data

df = pd.read_csv("full_cleaned.csv")

X = df.drop(columns=["failed"])
y = df["failed"]

# 2. Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Scaling (joblib)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "scaler.joblib")
print("Scaler saved")


# 4. Class weights (20% failed)

classes = np.unique(y_train)
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, class_weights_array))
print("Class weights:", class_weights)


# 5. Neural Network (L2 + Dropout)

model = Sequential([
    Dense(
        64,
        activation="relu",
        kernel_regularizer=regularizers.l2(0.01),
        input_shape=(X_train.shape[1],)
    ),
    Dropout(0.4),

    Dense(
        32,
        activation="relu",
        kernel_regularizer=regularizers.l2(0.1)
    ),
    Dropout(0.3),

    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy"
)


# 6. Early Stopping

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)


# 7. Train model (WITH CLASS WEIGHTS)
history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    class_weight=class_weights,
    verbose=1
)


# 8. Normal ROC-AUC

y_pred_prob = model.predict(X_test).ravel()
roc_auc = roc_auc_score(y_test, y_pred_prob)
print("ROC-AUC:", roc_auc)


# 9. Shuffled ROC-AUC (Leakage Check)

y_test_shuffled = np.random.permutation(y_test)
shuffled_auc = roc_auc_score(y_test_shuffled, y_pred_prob)
print("Shuffled ROC-AUC:", shuffled_auc)


# 10. ROC Curve

fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Neural Network")
plt.legend()
plt.show()


# 11. Save model

model.save("nn_model.keras")
print("Model saved")