import tensorflow as tf
import numpy as np
import json
import os
from tkinter import Tk, filedialog, Label, Button
from PIL import Image, ImageTk

# ------------------------------------------
# LOAD MODEL AND SUPPORT FILES
# ------------------------------------------
MODEL_PATH = "plant_disease_model_fixed.keras"
CLASS_NAMES_PATH = "class_names.json"
DISEASE_INFO_PATH = "disease_tips.json"

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load class names
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

# Load disease info JSON
with open(DISEASE_INFO_PATH, "r") as f:
    disease_info = json.load(f)

IMG_SIZE = (128, 128)

# ------------------------------------------
# PREDICTION FUNCTION
# ------------------------------------------
def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize(IMG_SIZE)
    img_array = np.expand_dims(np.array(img_resized) / 255.0, axis=0)
    
    predictions = model.predict(img_array, verbose=0)
    index = np.argmax(predictions)
    confidence = float(np.max(predictions))
    label = class_names[index]
    return label, confidence, img

# ------------------------------------------
# UI FUNCTION
# ------------------------------------------
def select_and_predict():
    file_path = filedialog.askopenfilename(
        title="Select a plant leaf image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    if not file_path:
        return

    label, confidence, img = predict(file_path)

    # Clear previous content
    for widget in window.winfo_children():
        widget.destroy()

    # Show image
    img_display = ImageTk.PhotoImage(img.resize((250, 250)))
    img_label = Label(window, image=img_display)
    img_label.image = img_display
    img_label.pack(pady=10)

    # Show results
    Label(window, text=f"🌿 Predicted Disease: {label}", font=("Arial", 16, "bold"), fg="green").pack(pady=5)
    Label(window, text=f"🔍 Confidence: {confidence*100:.2f}%", font=("Arial", 12)).pack(pady=5)

    # Get disease info from JSON
    info = disease_info.get(label, None)
    if info:
        Label(window, text=f"🩺 Description:", font=("Arial", 13, "bold")).pack(pady=(10, 0))
        Label(window, text=info["description"], wraplength=400, justify="left").pack()

        Label(window, text=f"🛡️ Prevention Tips:", font=("Arial", 13, "bold")).pack(pady=(10, 0))
        for tip in info["prevention"]:
            Label(window, text=f"• {tip}", wraplength=400, justify="left").pack(anchor="w", padx=20)

        Label(window, text=f"💊 Treatment Suggestions:", font=("Arial", 13, "bold")).pack(pady=(10, 0))
        for treat in info["treatment"]:
            Label(window, text=f"• {treat}", wraplength=400, justify="left").pack(anchor="w", padx=20)
    else:
        Label(window, text="❌ No additional info found for this class.", fg="red").pack()

    # Back button
    Button(window, text="🔁 Try Another Image", command=select_and_predict, bg="lightgreen").pack(pady=10)

# ------------------------------------------
# BUILD SIMPLE TKINTER UI
# ------------------------------------------
window = Tk()
window.title("🌿 Plant Disease Detection")
window.geometry("500x700")

Label(window, text="🌿 Plant Disease Detection System", font=("Arial", 18, "bold"), fg="green").pack(pady=20)
Label(window, text="Upload a leaf image to detect its disease and get treatment tips.", wraplength=400, justify="center").pack(pady=10)

Button(window, text="📤 Upload Image", command=select_and_predict, bg="lightblue", font=("Arial", 12)).pack(pady=20)

window.mainloop()
