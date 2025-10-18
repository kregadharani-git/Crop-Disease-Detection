import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# ---------------------------------
# 🌿 PAGE CONFIGURATION
# ---------------------------------
st.set_page_config(page_title="Plant Disease Detection", page_icon="🌱", layout="wide")

st.title("🌿 Plant Disease Detection System")
st.write("Upload an image of a plant leaf to detect whether it’s healthy or diseased using AI.")

# ---------------------------------
# ✅ LOAD MODEL AND CLASS NAMES DIRECTLY
# ---------------------------------
@st.cache_resource
def load_model_and_classes():
    # Load model directly from .keras (not from .pkl)
    model = tf.keras.models.load_model("plant_disease_model.keras", compile=False)
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    return model, class_names

try:
    model, class_names = load_model_and_classes()
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# ---------------------------------
# 🧩 IMAGE PREPROCESSING
# ---------------------------------
def preprocess_image(image, target_size=(128, 128)):
    image = image.convert("RGB")
    image = image.resize(target_size)
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ---------------------------------
# 📤 FILE UPLOAD SECTION
# ---------------------------------
uploaded_file = st.file_uploader("📸 Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Detect Disease"):
        st.info("Processing image... please wait.")
        img_array = preprocess_image(image)
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions)
        predicted_class = class_names[predicted_index]
        confidence = predictions[0][predicted_index] * 100

        st.subheader(f"🌱 Prediction: **{predicted_class}**")
        st.write(f"🎯 Confidence: {confidence:.2f}%")

        if "healthy" in predicted_class.lower():
            st.success("✅ The plant appears to be healthy.")
        else:
            st.error("⚠️ The plant may be diseased. Please inspect further.")
