#main.py
import h5py
import streamlit as st
import os
import torch
import numpy as np
from utils import (
    load_pytorch_model,
    process_h5_file,
    visualize_prediction)
#image_780.h5
#image_782.h5
# --- Page Config ---
st.set_page_config(page_title="Landslide Predictor", layout="wide")

st.title("🛰️ AI Landslide Prediction System (U-Net)")
st.markdown("""
This system uses **14-band Satellite Imagery** and a **PyTorch U-Net Architecture** to segment and predict landslide risk zones.
""")

# --- Hardware & Model Setup ---
st.sidebar.header("System Status")

# Hardware detection 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.sidebar.info(f"🖥️ Compute Device: **{device.type.upper()}**")

current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.abspath(os.path.join(current_dir, "..", "model", "best_model.pth"))

if not os.path.exists(model_path):
    st.sidebar.error("❌ Model Not Found")
    st.error(f"⚠️ PyTorch model file not found at: `{model_path}`")
    st.stop()

@st.cache_resource
def get_model():
    return load_pytorch_model(model_path, device)

try:
    model = get_model()
    st.sidebar.success("✅ Model Loaded Successfully")
except Exception as e:
    st.sidebar.error("❌ Error Loading Model")
    st.error(f"Failed to load model: {e}")
    st.stop()

# --- Upload Data ---
st.subheader("1. Upload Satellite Data")
uploaded_file = st.file_uploader("Upload an .h5 satellite image", type=["h5"])

if uploaded_file is not None:
    # Save temp file
    temp_file_path = "temp_input.h5"
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    st.subheader("2. Analyze & Predict")
    col1, col2 = st.columns([1, 2])
    
    with col1:
        input_tensor, rgb_view = process_h5_file(temp_file_path)
        st.image(rgb_view, caption="Satellite View (RGB)", use_column_width=True)
        
        if st.button("🚀 Run AI Segmentation"):
            with st.spinner("Processing through U-Net..."):
                # Inference
                input_tensor = input_tensor.to(device)
                
                with torch.no_grad():
                    outputs = model(input_tensor)
                    
                    # Apply Sigmoid and Threshold (same as Colab)
                    pred = torch.sigmoid(outputs)
                    pred_mask = (pred > 0.5).float()
                
                # Move back to CPU for visualization and squeeze dimensions
                pred_mask_np = pred_mask[0][0].cpu().numpy()
               
                with col2:
                    fig = visualize_prediction(rgb_view, pred_mask_np)
                    st.pyplot(fig)
                
                # Risk Analysis
                risk_percentage = (np.sum(pred_mask_np) / pred_mask_np.size) * 100
                if risk_percentage > 5.0:
                    st.error(f"⚠️ High Risk Detected! Landslide footprint covers ~{risk_percentage:.2f}% of the area.")
                elif risk_percentage > 0:
                    st.warning(f"🟡 Moderate Risk. Minor landslide features detected (~{risk_percentage:.2f}%).")
                else:
                    st.success("✅ No landslide features detected in this region.")
                    
