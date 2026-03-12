import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO
import os

# --- Page Configuration ---
st.set_page_config(page_title="VisionPro AI | CodeAlpha", page_icon="🎯", layout="wide")

# --- Load Custom CSS ---
def local_css(file_name):
    if os.path.exists(file_name):
        with open(file_name) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

local_css("assets/style.css")

# --- Header ---
st.markdown('<h1 class="main-title">🎯 VisionPro Object Tracker</h1>', unsafe_allow_html=True)

# --- Sidebar (Control Panel) ---
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    # Using pre-trained YOLO model [cite: 44]
    model_choice = st.selectbox("Intelligence Level", ["yolov8n.pt", "yolov8s.pt"])
    conf_val = st.slider("Confidence Threshold", 0.1, 1.0, 0.45)
    
    st.markdown("---")
    st.markdown(f"👤 **Intern:** Zain Ali Awan")
    st.markdown("🎓 **Role:** AI Intern @CodeAlpha")
    st.progress(100) # Task 4 is the final milestone!

# --- Main Analytics Dashboard ---
left_col, right_col = st.columns([2, 1])

with right_col:
    # High Contrast Analytics Card
    st.markdown('<div class="status-card">', unsafe_allow_html=True)
    st.markdown("### 📊 System Analytics")
    source = st.radio("Select Input Mode:", ["Video Upload", "Webcam Feed"])
    st.markdown(f"**Engine:** YOLOv8 (Tracking ID Enabled)")
    st.markdown(f"**Status:** <span style='color:#10b981'>🟢 Engine Ready</span>", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with left_col:
    if source == "Video Upload":
        # Video file input requirement [cite: 43]
        uploaded_video = st.file_uploader("📤 Upload Video Footage", type=['mp4', 'avi', 'mov'])
        if uploaded_video:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_video.read())
            
            cap = cv2.VideoCapture(tfile.name)
            st_frame = st.empty()
            
            if st.button("🚀 Run Object Tracking"):
                # Load the pre-trained model [cite: 44]
                model = YOLO(model_choice)
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break
                    
                    # TASK 4: Real-time detection & Tracking with IDs [cite: 45, 46, 47]
                    results = model.track(frame, persist=True, conf=conf_val)
                    
                    # Process frame to detect objects and draw bounding boxes [cite: 45]
                    res_plotted = results[0].plot()
                    
                    # Convert BGR to RGB for Streamlit display
                    res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                    st_frame.image(res_rgb, use_column_width=True)
                
                cap.release()
                st.balloons()
    else:
        st.info("Webcam integration selected. Ensure camera permissions are granted.")