import os
from datetime import datetime

import streamlit as st
from PIL import Image

from lego_converter.convert import convert_to_lego_task2, convert_to_lego_task3

# Set page title and icon
st.set_page_config(page_title="Pro Camera App", page_icon="📷", layout="wide")

st.title("📷 Continuous Capture Camera")

# --- Setup Local Storage ---
SAVE_DIR = "captured_images"
OUTPUT_DIR = "output_images"
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# --- Settings Section ---
with st.sidebar:
    st.header("Settings")
    auto_save = st.toggle("Enable Auto-save", value=True, help="If enabled, photos save instantly to disk.")
    st.info("When Auto-save is OFF, you can preview and choose to save or discard.")

# --- Logic: Saving Function ---
def save_image(img_buffer):
    img = Image.open(img_buffer)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"capture_{timestamp}.png"
    file_path = os.path.join(SAVE_DIR, filename)
    img.save(file_path)
    st.toast(f"Saved: {filename}")

# Define callback for Auto-save mode
def handle_auto_capture():
    if auto_save and st.session_state.camera_widget is not None:
        save_image(st.session_state.camera_widget)

# --- Camera Input Widget ---
# on_change only triggers when auto_save is True
st.camera_input("Take a photo", key="camera_widget", on_change=handle_auto_capture if auto_save else None)

# --- Manual Save/Discard Logic ---
if not auto_save and st.session_state.camera_widget is not None:
    st.subheader("Confirm Capture")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("💾 Save Photo", type="primary", use_container_width=True):
            save_image(st.session_state.camera_widget)
            # We don't need to manually clear; the next photo will overwrite the widget

# --- Live Gallery from Folder ---
st.divider()
st.subheader("📁 Local Folder Gallery")

# Allow upload of PNG images into the gallery (save only once per new upload)
uploaded_png = st.file_uploader("Upload PNG to gallery", type=["png"])
if uploaded_png is not None:
    # Only save when this is a new upload (not already processed on a previous rerun)
    upload_key = (uploaded_png.name, uploaded_png.size)
    if st.session_state.get("last_uploaded_key") != upload_key:
        img = Image.open(uploaded_png).convert("RGB")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"upload_{timestamp}.png"
        file_path = os.path.join(SAVE_DIR, filename)
        img.save(file_path)
        st.session_state["last_uploaded_key"] = upload_key
        st.toast(f"Uploaded: {filename}")
else:
    if "last_uploaded_key" in st.session_state:
        del st.session_state["last_uploaded_key"]

# Fetch all images in the directory (including uploaded ones)
image_files = [f for f in os.listdir(SAVE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

# Sort by newest first  
image_files.sort(reverse=True)

if image_files:
    # Display in a responsive grid
    cols = st.columns(4)
    for idx, file_name in enumerate(image_files):
        with cols[idx % 4]:
            img_path = os.path.join(SAVE_DIR, file_name)
            st.image(img_path, caption=file_name)

    # --- LEGO Conversion ---
    selected_name = st.selectbox("Select an image for LEGO conversion", image_files, index=0)
    selected_path = os.path.join(SAVE_DIR, selected_name)

    st.subheader("🧱 LEGO Conversion (Task 2)")
    if st.button("Task 2: Prewitt / Sobel / Laplacian"):
        with st.spinner("Computing LEGO with Prewitt, Sobel, Laplacian…"):
            prewitt_img, before_quant_prewitt, color_grid_prewitt, _edge_prewitt = convert_to_lego_task2(
                selected_path,
                edge_method="prewitt",
                return_color_grid=True,
                return_before_quant=True,
                return_morph_light=True,
            )
            sobel_img, before_quant_sobel, color_grid_sobel, _edge_sobel = convert_to_lego_task2(
                selected_path,
                edge_method="sobel",
                return_color_grid=True,
                return_before_quant=True,
                return_morph_light=True,
            )
            laplacian_img, before_quant_laplacian, color_grid_laplacian, _edge_laplacian = convert_to_lego_task2(
                selected_path,
                edge_method="laplacian",
                return_color_grid=True,
                return_before_quant=True,
                return_morph_light=True,
            )
        st.session_state["lego_prewitt"] = prewitt_img
        st.session_state["lego_sobel"] = sobel_img
        st.session_state["lego_laplacian"] = laplacian_img
        st.session_state["lego_before_quant_prewitt"] = before_quant_prewitt
        st.session_state["lego_before_quant_sobel"] = before_quant_sobel
        st.session_state["lego_before_quant_laplacian"] = before_quant_laplacian
        st.session_state["lego_color_grid_prewitt"] = color_grid_prewitt
        st.session_state["lego_color_grid_sobel"] = color_grid_sobel
        st.session_state["lego_color_grid_laplacian"] = color_grid_laplacian
        st.session_state["lego_source_name"] = selected_name
    if st.session_state.get("lego_prewitt") is not None:
        if st.session_state.get("lego_color_grid_prewitt") is not None:
            tg1, tg2, tg3 = st.columns(3)
            with tg1:
                st.image(st.session_state["lego_color_grid_prewitt"], caption="Color grid Prewitt (temp)")
            with tg2:
                st.image(st.session_state["lego_color_grid_sobel"], caption="Color grid Sobel (temp)")
            with tg3:
                st.image(st.session_state["lego_color_grid_laplacian"], caption="Color grid Laplacian (temp)")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(st.session_state["lego_prewitt"], caption="Prewitt LEGO")
            if st.button("💾 Save Prewitt", key="save_prewitt"):
                dest = os.path.join(OUTPUT_DIR, f"lego_task2_prewitt_{timestamp}.png")
                st.session_state["lego_prewitt"].save(dest)
                st.toast(f"Saved: {dest}")
        with c2:
            st.image(st.session_state["lego_sobel"], caption="Sobel LEGO")
            if st.button("💾 Save Sobel", key="save_sobel"):
                dest = os.path.join(OUTPUT_DIR, f"lego_task2_sobel_{timestamp}.png")
                st.session_state["lego_sobel"].save(dest)
                st.toast(f"Saved: {dest}")
        with c3:
            st.image(st.session_state["lego_laplacian"], caption="Laplacian LEGO")
            if st.button("💾 Save Laplacian", key="save_laplacian"):
                dest = os.path.join(OUTPUT_DIR, f"lego_task2_laplacian_{timestamp}.png")
                st.session_state["lego_laplacian"].save(dest)
                st.toast(f"Saved: {dest}")

    # --- LEGO Conversion (Task 3) ---
    st.subheader("🧱 LEGO Conversion (Task 3)")
    if st.button("Task 3: Multi-size bricks & extended colors"):
        with st.spinner("Computing LEGO Task 3…"):
            task3_img, task3_summary = convert_to_lego_task3(selected_path)
        st.session_state["lego_task3_img"] = task3_img
        st.session_state["lego_task3_summary"] = task3_summary
        st.session_state["lego_task3_source_name"] = selected_name
    if st.session_state.get("lego_task3_img") is not None:
        st.image(st.session_state["lego_task3_img"], caption="Task 3 LEGO (multi-size bricks)")
        summary = st.session_state.get("lego_task3_summary") or {}
        total = summary.get("total", 0)
        st.markdown(f"**Brick summary:** {total} bricks total")
        type_counts = [(k, v) for k, v in summary.items() if k != "total"]
        type_counts.sort(key=lambda x: (-x[1], x[0]))
        if type_counts:
            cols = st.columns(min(len(type_counts), 4))
            for idx, (brick_type, count) in enumerate(type_counts):
                with cols[idx % len(cols)]:
                    st.metric(brick_type, count)
        if st.button("💾 Save Task 3", key="save_task3"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = os.path.join(OUTPUT_DIR, f"lego_task3_{timestamp}.png")
            st.session_state["lego_task3_img"].save(dest)
            st.toast(f"Saved: {dest}")
else:
    st.info("No images found in the captured_images folder yet.")