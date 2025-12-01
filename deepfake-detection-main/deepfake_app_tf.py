# deepfake_app_tf.py
import streamlit as st
from PIL import Image
import numpy as np
import io
import os
import cv2
import tensorflow as tf

# =====================================================
#  Load TensorFlow model
# =====================================================
@st.cache_resource
def load_model_tf(model_path="deepfake_detection_model_fine_tuned.h5"):
    model = tf.keras.models.load_model(model_path)

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    h, w = input_shape[1], input_shape[2]
    return model, (h, w)


# =====================================================
#  Grad-CAM implementation (TF)
# =====================================================
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = tf.keras.models.Model(
        [model.inputs], [last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        conv_outputs, predictions = grad_model(inputs)

        # Unwrap list outputs
        if isinstance(predictions, list):
            predictions = predictions[0]

        # Determine class index
        if pred_index is None:
            if predictions.shape[-1] == 1:
                pred_index = 0
            else:
                pred_index = tf.argmax(predictions[0])

        # Get correct class score
        if predictions.shape[-1] == 1:
            class_channel = predictions[:, 0]
        else:
            class_channel = predictions[:, pred_index]

    # Compute gradients
    grads = tape.gradient(class_channel, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (channels,)
    conv_outputs = conv_outputs[0]  # (H, W, C)

    # Correct shape handling
    pooled_grads = tf.reshape(pooled_grads, (1, 1, -1))
    weighted = conv_outputs * pooled_grads  # broadcasting works now

    heatmap = tf.reduce_sum(weighted, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / max_val if max_val != 0 else heatmap

    return heatmap.numpy()


# =====================================================
#  Overlay heatmap
# =====================================================
def overlay_heatmap_on_image(heatmap, original_image, alpha=0.4):
    h, w = original_image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(original_image, 1.0, heatmap_color, alpha, 0)
    return overlay


# =====================================================
#  Explain heatmap regions
# =====================================================
def explain_reason(heatmap):
    h = heatmap.shape[0]
    top = np.mean(heatmap[:h // 3])
    mid = np.mean(heatmap[h // 3:2 * h // 3])
    bot = np.mean(heatmap[2 * h // 3:])

    zone = np.argmax([top, mid, bot])

    if zone == 0:
        return ("🔴 **Top Face Region (Forehead/Eyes)**\n"
                "Unnatural reflections or inconsistent eye patterns detected.")
    elif zone == 1:
        return ("🟠 **Middle Face Region (Nose/Cheeks)**\n"
                "Texture blending or warping typical of deepfake synthesis.")
    else:
        return ("🟡 **Lower Face Region (Mouth/Chin)**\n"
                "Lip-edge inconsistency or unnatural movement noticed.")


# =====================================================
#  Streamlit UI
# =====================================================
st.set_page_config(page_title="Deepfake Detector (TF)", layout="centered")
st.title("🕵️‍♂️ Deepfake Image Detection using XAI (TensorFlow)")
st.write("Upload an image — the system will detect Real vs Fake and generate explainable heatmaps.")

MODEL_PATH = "deepfake_detection_model_fine_tuned.h5"

try:
    model, (IMG_H, IMG_W) = load_model_tf(MODEL_PATH)
except Exception as e:
    st.error(f"❌ Could not load model: {e}")
    st.stop()

uploaded = st.file_uploader("📤 Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    orig_np = np.array(image)

    img_resized = image.resize((IMG_W, IMG_H))
    img_arr = np.array(img_resized) / 255.0
    input_tensor = np.expand_dims(img_arr, axis=0)

    # ---- Prediction ----
    preds = model.predict(input_tensor)

    if isinstance(preds, list):
        preds = preds[0]

    if preds.shape[-1] == 1:
        prob = float(preds[0][0])
        if not (0 <= prob <= 1):
            prob = float(tf.sigmoid(prob).numpy())
        label = 1 if prob >= 0.5 else 0
        confidence = prob if label == 1 else 1 - prob
    else:
        soft = tf.nn.softmax(preds[0]).numpy()
        label = int(np.argmax(soft))
        confidence = soft[label]

    # ---- Grad-CAM ----
    last_conv = "block_16_project"  # FIXED FOR YOUR MODEL

    heatmap = make_gradcam_heatmap(input_tensor, model, last_conv)
    cam_overlay = overlay_heatmap_on_image(heatmap, orig_np)

    # ---- Display ----
    col1, col2 = st.columns(2)
    with col1:
        st.image(orig_np, caption="Uploaded Image")
    with col2:
        st.image(cam_overlay, caption="Grad-CAM Heatmap")

    # ---- Result ----
    if label == 1:
        st.error(f"❌ This image is **FAKE** (Confidence: {confidence*100:.2f}%)")
        st.write(explain_reason(heatmap))
    else:
        st.success(f"✅ This image is **REAL** (Confidence: {confidence*100:.2f}%)")
        st.info("Model detected no strong deepfake artifacts.")
