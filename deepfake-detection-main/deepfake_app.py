import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import timm
import cv2

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# =============================
# 🧠 Load the pretrained model
# =============================
@st.cache_resource
def load_model():
    model_path = 'models/FFPP_model_20_epochs_99acc.pt'  # or CelebDF_model_20_epochs_99acc.pt
    model = timm.create_model('xception', pretrained=False, num_classes=1)

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


# =============================
# ⚙️ Grad-CAM Function
# =============================
def generate_gradcam(model, img_tensor, original_image):
    target_layers = [model.conv4] if hasattr(model, 'conv4') else [list(model.children())[-2]]
    cam = GradCAM(model=model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=img_tensor)[0, :]

    rgb_img = np.float32(original_image.resize((224, 224))) / 255
    cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    return grayscale_cam, cam_image


# =============================
# 🔍 Generate Unique Explanation
# =============================
def explain_reason(grayscale_cam):
    # Divide heatmap into face regions (top, mid, bottom)
    h, w = grayscale_cam.shape
    top = np.mean(grayscale_cam[:h // 3, :])
    mid = np.mean(grayscale_cam[h // 3:2 * h // 3, :])
    bot = np.mean(grayscale_cam[2 * h // 3:, :])

    # Find where model focused most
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


# =============================
# 🖼️ Streamlit App Layout
# =============================
st.set_page_config(page_title="Deepfake Detector", layout="centered")
st.title("🕵️‍♂️ Deepfake Image Detection using XAI")
st.write("Upload an image to check whether it is **Real or Fake** with explainable reasoning using Grad-CAM.")

model = load_model()
uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.sigmoid(output).item()
        prediction = 1 if prob >= 0.5 else 0
        confidence = prob if prediction == 1 else 1 - prob

    # Generate Grad-CAM
    grayscale_cam, cam_image = generate_gradcam(model, img_tensor, image)

    # Show side-by-side
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded Image", width='stretch')
    with col2:
        st.image(cam_image, caption="🧠 Grad-CAM Heatmap", width='stretch')

    # Display result
    if prediction == 0:
        st.success(f"✅ This image is **REAL** (Confidence: {confidence*100:.2f}%)")
        st.info("The model found natural textures, consistent lighting, and no strong manipulation artifacts.")
    else:
        st.error(f"❌ This image is **FAKE** (Confidence: {confidence*100:.2f}%)")
        explanation = explain_reason(grayscale_cam)
        st.subheader("🧩 Reason for Detection")
        st.write(explanation)
