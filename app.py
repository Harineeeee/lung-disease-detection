import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the model (make sure the model file is in the same folder)
model = load_model('D:\Academics\streamlit pro\my_model1.keras')  # Adjust if the model file name is different
class_labels = [ "BACTERIAL PNEUMONIA", "COVID-19","NORMAL" ,"TUBERCULOSIS","VIRAL PNEUMONIA"]

# Streamlit interface
st.title("Lung Disease Prediction")

uploaded_file = st.file_uploader("Choose an image...", type="jpg")

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(240, 240))  # Adjust size as needed
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = img_array / 255.0 

    # Make predictions
    prediction = model.predict(img_array)
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
    st.write(f"Prediction: {prediction}")
 # Get the class with highest confidence
    predicted_class_index = np.argmax(prediction[0])
    predicted_label = class_labels[predicted_class_index]
    confidence = prediction[0][predicted_class_index]

    # Show image and prediction
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
    st.write(f"🩺 **Prediction:** {predicted_label}")
    st.write(f"📊 **Confidence:** {confidence:.2f}")

    # Show all class probabilities
    st.write("🔍 Class Probabilities:")
    for i, label in enumerate(class_labels):
        st.write(f"{label}: {prediction[0][i]:.2f}")