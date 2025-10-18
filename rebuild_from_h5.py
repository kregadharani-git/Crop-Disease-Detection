import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Sequential

print("🏗️ Rebuilding model from .h5 backup...")

# 1️⃣ Load weights from your existing H5 backup
h5_path = "plant_disease_model.h5"

# 2️⃣ Rebuild the same architecture manually
base_model = MobileNetV2(input_shape=(128, 128, 3), include_top=False, weights='imagenet')
base_model.trainable = False

# ⚠️ Adjust the number of classes if different (PlantVillage ≈ 38)
num_classes = 38

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dense(num_classes, activation='softmax')
])

# 3️⃣ Load weights directly from the .h5 file
try:
    model.load_weights(h5_path)
    print("✅ Weights loaded successfully from .h5")
except Exception as e:
    print("⚠️ Could not load weights directly, trying full load ...")
    model = tf.keras.models.load_model(h5_path, compile=False)
    print("✅ Loaded full model from .h5")

# 4️⃣ Re-save the clean version
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.save("plant_disease_model_fixed.keras")

print("🎉 Saved clean fixed model as 'plant_disease_model_fixed.keras'")
