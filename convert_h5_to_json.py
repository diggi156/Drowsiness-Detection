import h5py
from tensorflow.keras.models import model_from_json
import os

MODEL_H5 = os.path.join("models", "cnnCat2.h5")
MODEL_JSON = os.path.join("models", "cnnCat2.json")

# Open the H5 file with h5py
with h5py.File(MODEL_H5, 'r') as f:
    # Reconstruct model from the H5 groups
    model = model_from_json(f.attrs.get('model_config'))

# Save JSON
with open(MODEL_JSON, "w") as json_file:
    json_file.write(model.to_json())

print(f"Model JSON saved to {MODEL_JSON}")
