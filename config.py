import os

BASE_DIR = r"D:\kota_delivery_time"

RAW_DATA_DIR       = os.path.join(BASE_DIR, "datasets", "gauravmalik26", "food-delivery-dataset", "versions", "1")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

RAW_FILE           = os.path.join(RAW_DATA_DIR,       "train.csv")
CLEAN_FILE         = os.path.join(PROCESSED_DATA_DIR, "kota_clean.csv")
FEATURES_FILE      = os.path.join(PROCESSED_DATA_DIR, "kota_features.csv")
BEST_TIME_FILE     = os.path.join(PROCESSED_DATA_DIR, "kota_best_time.csv")

OUTPUTS_DIR        = os.path.join(BASE_DIR, "outputs")
MODELS_DIR         = os.path.join(BASE_DIR, "models")
MODEL_FILE         = os.path.join(MODELS_DIR, "xgboost_model.pkl")
HEATMAP_FILE       = os.path.join(OUTPUTS_DIR, "kota_heatmap.html")

for path in [PROCESSED_DATA_DIR, OUTPUTS_DIR, MODELS_DIR]:
    os.makedirs(path, exist_ok=True)

print("All paths ready.")
