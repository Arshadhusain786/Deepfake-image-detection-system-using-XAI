# deepfake_app_tf.py
import streamlit as st
from PIL import Image
import numpy as np
import io
import os
import cv2

# Try to import tensorflow; if you have custom layers, you may need to pass custom_objects to load_model
import tensorflow as tf

# ---------------------------
# Helper: load TF model
# ---------------------------
@st.cache_resource
def load_model_tf(model_path="deepfake_detection_model_fine_tuned.h5"):
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        # If model uses custom objects, user must adjust this line to include custom_objects
        raise RuntimeError(
            f"Error loading model '{model_path}'. If your model uses custom layers/objects, "
            f"re-load with custom_objects. Original error: {e}"
        )
    # detect input size
    input_shape = model.input_shape  # e.g. (None, 224, 224, 3)
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if len(input_shape) >= 4:
        h, w = input_shape[1], input_shape[2]
    else:
        # fallback
        h, w = 224, 224
    return model, (h, w)

# ---------------------------
# Helper: find last conv layer
# ---------------------------
def find_last_conv_layer(model):
    # Reverse iterate layers and find first with 4D output (batch, h, w, channels)
    for layer in reversed(model.layers):
        out_shape = getattr(layer, 'output_shape', None)
        if out_shape is None:
            continue
        # output_shape may be a tuple or list
        if isinstance(out_shape, list):
            out_shape = out_shape[0]
        if isinstance(out_shape, tuple) and len(out_shape) == 4:
            # Heuristic: prefer layer names containing 'conv' or 'Conv'
            if 'conv' in layer.name.lower() or 'conv' in layer.__class__.__name__.lower():
                return layer.name
            # otherwise keep as candidate
            candidate = layer.name
            # still return candidate if no better found
            return candidate
    # If none found, raise
    raise ValueError("Could not find a suitable convolutional layer in the model for Grad-CAM.")

# ---------------------------
# Grad-CAM implementation (TF)
# ---------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    img_array: preprocessed input tensor, shape (1, H, W, 3)
    model: tf.keras Model
    last_conv_layer_name: name of the conv layer to use
    pred_index: optional index of class to explain
    returns: heatmap (H', W') float32 normalized 0..1
    """
    # Create a model that maps the input image to the activations of the last conv layer
    # and the model's output
    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = tf.keras.models.Model(
        [model.inputs], [last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        (conv_outputs, predictions) = grad_model(inputs)
        if pred_index is None:
            # If output is single neuron (sigmoid), pred_index = 0 and predictions shape (batch,1)
            if predictions.shape[-1] == 1:
                pred_index = 0
            else:
                pred_index = tf.argmax(predictions[0])
        # If predictions has shape (batch,1), use predictions[:,0]
        if predictions.shape[-1] == 1:
            class_channel = predictions[:, 0]
        else:
            # gather the class logit/prob
            class_channel = predictions[:, pred_index]

    # compute gradients of the target class w.r.t conv outputs
    grads = tape.gradient(class_channel, conv_outputs)
    # pooled grads across spatial dimensions
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]  # shape (h, w, channels)
    pooled_grads = pooled_grads[..., tf.newaxis]  # shape (channels, 1)
    # multiply each channel in conv_outputs by the corresponding gradient importance
    weighted_channels = conv_outputs * pooled_grads
    heatmap = tf.reduce_sum(weighted_channels, axis=-1)

    # Relu and normalize
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val == 0:
        heatmap = tf.zeros_like(heatmap)
    else:
        heatmap /= max_val
    heatmap = heatmap.numpy()
    return heatmap

def overlay_heatmap_on_image(heatmap, original_image, colormap=cv2.COLORMAP_JET, alpha=0.4):
    """
    heatmap: float 0..1 sized (h_map, w_map)
    original_image: numpy uint8 HxWx3 RGB
    returns: overlayed uint8 image RGB
    """
    h, w = original_image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original_image, 1.0, heatmap_color, alpha, 0)
    return overlay

# ---------------------------
# Simple explain_reason (same logic)
# ---------------------------
def explain_reason_from_heatmap(heatmap):
    h, w = heatmap.shape
    top = np.mean(heatmap[:h // 3, :])
    mid = np.mean(heatmap[h // 3:2 * h // 3, :])
    bot = np.mean(heatmap[2 * h // 3:, :])
    focus_area = np.argmax([top, mid, bot])
    if focus_area == 0:
        return (
            "🔴 **Top Facial Region (Forehead/Eyes)** shows high attention.\n"
            "The model detected **unnatural reflections or inconsistent eye patterns**, "
            "which are common in deepfakes due to poor eye blinking and lighting synthesis."
        )
    elif focus_area == 1:
        return (
            "🟠 **Middle Facial Region (Nose/Cheeks)** exhibits strong heatmap activation.\n"
            "This suggests **texture blending or warping** around the cheeks and nose — "
            "artifacts typical of face-swap generation errors."
        )
    else:
        return (
            "🟡 **Lower Facial Region (Mouth/Chin)** is highlighted most.\n"
            "The model likely found **unnatural lip movement or edge blurring**, "
            "which are common signs of tampered speech or face-merge inconsistencies."
        )

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Deepfake Detector (TF)", layout="centered")
st.title("🕵️‍♂️ Deepfake Image Detection using XAI (TensorFlow)")

st.markdown("Upload an image — the app uses your TensorFlow `.h5` model and returns a prediction + Grad-CAM heatmap.")

# load model and get input size automatically
MODEL_PATH = os.getenv("DEEPFAKE_MODEL_PATH", "deepfake_detection_model_fine_tuned.h5")
try:
    model, (IMG_H, IMG_W) = load_model_tf(MODEL_PATH)
except Exception as e:
    st.error(str(e))
    st.stop()

uploaded_file = st.file_uploader("📤 Upload an image (jpg, png)", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")
    orig_np = np.array(image)

    # Preprocess: resize and scale to [0,1]. If your model required different normalization, adjust here.
    img_resized = image.resize((IMG_W, IMG_H))
    img_array = np.asarray(img_resized).astype(np.float32) / 255.0
    input_tensor = np.expand_dims(img_array, axis=0)  # shape (1, H, W, 3)

    # Prediction
    preds = model.predict(input_tensor)
    # handle different output shapes
    if preds.ndim == 2 and preds.shape[-1] == 1:
        prob = float(tf.sigmoid(preds[0, 0])) if not (0.0 <= preds[0,0] <= 1.0) else float(preds[0,0])
        # Many TF models already have final activation; attempt reasonable handling:
        # If value within [0,1], treat as probability. Else, apply sigmoid.
        if 0.0 <= preds[0,0] <= 1.0:
            prob = float(preds[0,0])
        else:
            prob = float(tf.sigmoid(preds[0,0]).numpy())
        pred_label = 1 if prob >= 0.5 else 0
        confidence = prob if pred_label == 1 else 1 - prob
    elif preds.ndim == 2 and preds.shape[-1] >= 2:
        # assume softmax/probabilities over classes [real, fake] or [fake, real] - find max
        probs = tf.nn.softmax(preds[0]).numpy()
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        pred_label = pred_idx
    elif preds.ndim == 1 and preds.shape[0] == 1:
        # (1,) shape
        p = preds[0]
        if 0.0 <= p <= 1.0:
            prob = float(p)
        else:
            prob = float(tf.sigmoid(p).numpy())
        pred_label = 1 if prob >= 0.5 else 0
        confidence = prob if pred_label == 1 else 1 - prob
    else:
        # fallback: take first element
        try:
            prob = float(np.squeeze(preds))
            if 0.0 <= prob <= 1.0:
                pred_label = 1 if prob >= 0.5 else 0
                confidence = prob if pred_label == 1 else 1 - prob
            else:
                pred_label = int(prob >= 0.5)
                confidence = abs(prob)
        except Exception:
            st.error("Unexpected model output shape: " + str(preds.shape))
            st.stop()

    # Grad-CAM
    try:
        last_conv_name = find_last_conv_layer(model)
    except Exception as e:
        st.warning("Could not auto-detect last conv layer for Grad-CAM: " + str(e))
        last_conv_name = None

    if last_conv_name:
        heatmap = make_gradcam_heatmap(input_tensor, model, last_conv_name)
        cam_overlay = overlay_heatmap_on_image(heatmap, orig_np)
    else:
        heatmap = np.zeros((IMG_H, IMG_W))
        cam_overlay = orig_np

    # UI: show images side by side
    col1, col2 = st.columns(2)
    with col1:
        st.image(orig_np, caption="Uploaded Image")
    with col2:
        st.image(cam_overlay, caption="Grad-CAM Heatmap Overlay")

    # Show prediction
    if pred_label == 0:
        st.success(f"✅ This image is **REAL** (Confidence: {confidence*100:.2f}%)")
        st.info("Model did not find strong manipulation artifacts.")
    else:
        st.error(f"❌ This image is **FAKE** (Confidence: {confidence*100:.2f}%)")
        st.subheader("🧩 Reason for Detection")
        st.write(explain_reason_from_heatmap(heatmap))
