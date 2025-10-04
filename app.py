# app.py
import streamlit as st
import numpy as np
import joblib
from PIL import Image, ImageOps
import tensorflow as tf

st.set_page_config(page_title="CIFAR-10 CNN Classifier", page_icon="🖼️", layout="centered")

# --- Load model & classes ---
@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model("cifar_cnn_model.h5")
    classes = joblib.load("cifar10_classes.joblib")
    return model, classes

model, class_names = load_model_and_classes()

st.title("🖼️ CIFAR-10 CNN Classifier")
st.write("Upload an image (any size) and get top-3 predictions from a trained CNN.")

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

def preprocess_image(pil_img):
    # Ensure RGB
    img = pil_img.convert("RGB")
    # Resize to 32x32
    img = img.resize((32, 32), Image.Resampling.LANCZOS)
    #img = ImageOps.fit(img, (32, 32), Image.ANTIALIAS)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    st.write("Preprocessing image and predicting...")

    x = preprocess_image(image)
    preds = model.predict(x)[0]  # shape: (10,)
    
    # top-3
    top3_idx = preds.argsort()[-3:][::-1]
    top3 = [(class_names[i], float(preds[i])) for i in top3_idx]

    st.markdown("### 🔎 Top 3 Predictions")
    for name, p in top3:
        st.write(f"**{name}** — {p*100:.2f}%")
    
    # Bar chart for all classes
    prob_df = {class_names[i]: float(preds[i]) for i in range(len(class_names))}
    st.bar_chart(list(prob_df.values()), use_container_width=True, height=200)
    # create nicer labeled bar chart
    import pandas as pd
    df = pd.DataFrame.from_dict(prob_df, orient="index", columns=["probability"])
    df = df.sort_values("probability", ascending=True)
    st.pyplot()  # placeholder: ensure matplotlib available
    st.table(df.sort_values("probability", ascending=False).style.format("{:.2%}"))
