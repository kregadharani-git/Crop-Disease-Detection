import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Sequential
import zipfile, os

keras_file = "plant_disease_model.keras"
extract_dir = "extracted_model"

# -------------------------------
# 1. Extract internal files
# -------------------------------
if not os.path.exists(extract_dir):
    os.makedirs(extract_dir)

print("📦 Extracting weights from .keras file ...")
with zipfile.ZipFile(keras_file, 'r') as zf:
    zf.extractall(extract_dir)

weights_path = os.path.join(extract_dir, "variables", "variables.data-00000-of-00001")
index_path = os.path.join(extract_dir, "variables", "variables.index")

if not (os.path.exists(weights_path) and os.path.exists(index_path)):
    raise FileNotFoundError("❌ Could not find weights inside .keras file.")

print("✅ Extracted raw weights successfully.")

# -------------------------------
# 2. Rebuild clean architecture
# -------------------------------
print("🏗️ Rebuilding MobileNetV2 architecture ...")
base_model = MobileNetV2(input_shape=(128, 128, 3), include_top=False, weights='imagenet')
base_model.trainable = False

# You can adjust Dense(128) if your model used another size
new_model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dense(38, activation='softmax')  # 38 is common for PlantVillage, change if needed
])

new_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# -------------------------------
# 3. Load weights manually
# -------------------------------
print("⚙️ Loading extracted weights ...")
ckpt = tf.train.Checkpoint(model=new_model)
ckpt.restore(os.path.join(extract_dir, "variables", "variables")).expect_partial()

print("✅ Weights restored. Saving fixed model ...")

# -------------------------------
# 4. Save clean model
# -------------------------------
new_model.save("plant_disease_model_fixed.keras")
print("🎉 Saved clean model as 'plant_disease_model_fixed.keras'")
