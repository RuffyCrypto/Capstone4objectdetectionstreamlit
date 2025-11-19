import io
import base64
import re
import requests
from PIL import Image
import streamlit as st

# =====================
# CONFIG
# =====================
API_URL = "https://purwadhika-capstone4-object-detection.onrender.com/detect"

st.set_page_config(
    page_title="Capstone 4 – Object Detection",
    page_icon="🧠",
    layout="centered",
)

st.title("🍜 Capstone 4 – Makanan Detection")
st.write("Upload gambar makanan, nanti model YOLOv12 di Render yang inferensi.")

# =====================
# SIDEBAR
# =====================
st.sidebar.header("Inference Settings")

conf = st.sidebar.slider(
    "Confidence threshold",
    min_value=0.1,
    max_value=0.99,
    value=0.5,
    step=0.05,
)

st.sidebar.markdown("---")
st.sidebar.write("Backend API:")
st.sidebar.code(API_URL, language="text")

# =====================
# MAIN UI
# =====================
uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show original image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_column_width=True)

    if st.button("Run detection"):
        with st.spinner("Sending to backend and running detection..."):
            try:
                # prepare multipart/form-data for backend
                files = {
                    "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type),
                }
                data = {
                    "conf": str(conf),
                }
                resp = requests.post(API_URL, files=files, data=data, timeout=300)

                if resp.status_code != 200:
                    st.error(f"Backend returned status code {resp.status_code}")
                    st.text(resp.text)
                else:
                    result = resp.json()

                    # Show raw JSON (inside expander biar nggak makan tempat)
                    with st.expander("Raw response JSON"):
                        st.json(result)

                    if result.get("ok"):
                        st.success("Detection succeeded ✅")

                        # --- YOLO logs from backend ---
                        stdout = result.get("stdout", "")

                        # === NEW: Calorie counter ===
                        # Contoh baris:
                        # 0: 640x640 1 Capcay -67 kal per 100gr-, 88098.4ms
                        calories_per_100 = None
                        food_label = None

                        if stdout:
                            # ambil nama class + kalori, kalau ada
                            # cari pola " -67 kal per 100gr-"
                            m = re.search(r'(.+?)-\s*(\d+)\s*kal per 100gr-', stdout)
                            if m:
                                # m.group(1) = nama makanan, m.group(2) = angka kalori
                                food_label = m.group(1).split()[-1] if m.group(1) else None
                                calories_per_100 = int(m.group(2))

                        if calories_per_100 is not None:
                            st.subheader("Calorie Counter")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Kalori per 100gr", f"{calories_per_100} kcal")
                            with col2:
                                st.write("Perkiraan dari label model")
                        else:
                            st.info("Kalori tidak berhasil diparsing dari output model. Pastikan format label seperti '-67 kal per 100gr-'.")

                        # Tampilkan stdout di expander
                        if stdout:
                            with st.expander("Backend stdout (YOLO logs)"):
                                st.code(stdout)

                        # ==== Annotated image from base64 ====
                        b64_img = result.get("annotated_image_b64")
                        if b64_img:
                            try:
                                img_bytes = base64.b64decode(b64_img)
                                img = Image.open(io.BytesIO(img_bytes))
                                st.subheader("Detected image (with bounding boxes)")
                                st.image(img, use_column_width=True)
                            except Exception as e:
                                st.warning(f"Gagal decode annotated_image_b64: {e}")
                        else:
                            st.info("annotated_image_b64 not found in response.")
                        # ==============================================

                    else:
                        st.error("Detection failed ❌")
                        stderr = result.get("stderr", "")
                        if stderr:
                            st.subheader("Backend stderr")
                            st.code(stderr)
            except Exception as e:
                st.error(f"Error calling backend: {e}")
