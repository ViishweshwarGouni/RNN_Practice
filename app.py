import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from pathlib import Path
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "rnn_model.keras"

@st.cache_resource
def load_rnn_model():

    if not MODEL_PATH.exists():
        st.error(f"Model not found:\n{MODEL_PATH}")
        st.stop()

    return load_model(MODEL_PATH)

model = load_rnn_model()

st.title("🔢 Handwritten Digit Recognition")

uploaded_file = st.file_uploader(
    "Upload Digit Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(image, width=200)

    img_array = np.array(image)

    if img_array.mean() > 127:
        image = ImageOps.invert(image)

    image = image.resize((28, 28))

    img_array = np.array(image).astype("float32") / 255.0

    img_array = img_array.reshape(1, 28, 28)

    prediction = model.predict(img_array, verbose=0)

    digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction)) * 100

    st.success(f"Predicted Digit: {digit}")
    st.info(f"Confidence: {confidence:.2f}%")

    df = pd.DataFrame(
        prediction[0],
        index=[f"Digit {i}" for i in range(10)],
        columns=["Probability"]
    )

    st.subheader("Prediction Probabilities")

    st.bar_chart(df)

st.markdown("---")
st.caption("Built using Streamlit and TensorFlow")