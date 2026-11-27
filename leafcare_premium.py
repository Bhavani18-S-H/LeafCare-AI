from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from io import BytesIO
import streamlit as st
from PIL import Image
from datetime import datetime
import pandas as pd
import json
import numpy as np
import tensorflow as tf

st.set_page_config(
    page_title="LeafCare AI | Plant Health Studio",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- VISUAL THEME ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root { --forest:#244638; --sage:#8FA58D; --cream:#F7F6F0; --ink:#263A30; }
.stApp { background:var(--cream); color:var(--ink); }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
h1,h2,h3 { color:var(--forest) !important; }
.block-container { max-width:1250px; padding-top:2rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#203F33,#315B49); }
[data-testid="stSidebar"] * { color:#F7F6F0 !important; }
.hero {
 background:linear-gradient(120deg,#E8EFE5,#F7F6F0);
 border:1px solid #DCE7DA; border-radius:24px; padding:34px;
}
.eyebrow { color:#69816D; font-size:11px; font-weight:700; letter-spacing:2px; }
.hero-title { font-family:'Playfair Display',Georgia,serif; color:#244638;
 font-size:clamp(36px,4.5vw,56px); line-height:1.08; margin:12px 0; }
.hero-copy { color:#68786D; font-size:15px; line-height:1.7; }
.panel { background:white; border:1px solid #E5E9E1; border-radius:18px; padding:22px; min-height:145px; }
.panel-kicker { color:#7A897D; font-size:10px; font-weight:700; letter-spacing:1.5px; }
.panel-title { color:#244638; font-size:19px; font-weight:700; margin:8px 0; }
.panel-copy { color:#748278; font-size:13px; line-height:1.6; }
div.stButton > button { background:#315B49; color:white; border:0; border-radius:11px; font-weight:600; }
div.stButton > button:hover { background:#244638; color:white; }
[data-testid="stFileUploader"] { background:#F2F6EF; border:1px dashed #9DB39C; border-radius:15px; padding:12px; }
hr { border-color:#E5E9E1; }
</style>
""", unsafe_allow_html=True)


# ---------- AI MODEL ----------
IMG_SIZE = (128, 128)

@st.cache_resource
def load_leafcare_model():
    model = tf.keras.models.load_model(
        "model/leafcare_model.keras"
    )

    with open("model/class_names.json", "r") as f:
        class_names = json.load(f)

    if model.output_shape[-1] != len(class_names):
        raise ValueError("Model output and class labels do not match.")

    return model, class_names


try:
    model, class_names = load_leafcare_model()
    model_ready = True

except Exception as e:
    model = None
    class_names = []
    model_ready = False
    st.error(f"AI model loading failed: {e}")

# ---------- PDF REPORT FUNCTION ----------

def create_scan_report(plant_name, confidence, top_predictions):

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4

    pdf.setTitle("LeafCare AI Scan Report")

    pdf.setFillColorRGB(0.19, 0.36, 0.26)
    pdf.rect(0, height - 110, width, 110, fill=1)

    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont("Helvetica-Bold", 24)
    pdf.drawString(50, height - 55, "LeafCare AI")

    pdf.setFont("Helvetica", 12)
    pdf.drawString(50, height - 78, "Plant Health Scan Report")

    pdf.setFillColorRGB(0.15, 0.22, 0.17)
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, height - 155, "AI Detection Result")

    pdf.setFont("Helvetica", 12)
    pdf.drawString(50, height - 190, f"Prediction: {plant_name}")
    pdf.drawString(50, height - 215, f"Confidence: {confidence:.2f}%")

    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, height - 270, "Top 3 Predictions")

    y = height - 300

    pdf.setFont("Helvetica", 11)

    for name, score in top_predictions:
        pdf.drawString(60, y, f"{name}: {score:.2f}%")
        y -= 25

    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(
        50, 60,
        "Note: AI predictions are estimates, not confirmed plant diagnoses."
    )

    pdf.save()
    buffer.seek(0)

    return buffer

# ---------- SESSION STATE ----------
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

# ---------- HOME NAVIGATION FIX ----------
if "navigation_target" not in st.session_state:
    st.session_state.navigation_target = None

if st.session_state.navigation_target is not None:
    st.session_state.navigation_page = st.session_state.navigation_target
    st.session_state.navigation_target = None

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## 🌿 LeafCare AI")
    st.caption("PLANT HEALTH STUDIO")
    st.divider()
    

    page = st.radio(
        "EXPLORE",
        options=[
            "Home",
            "AI Detection",
            "Plant Library",
            "Care Guide",
            "Scan History",
            "About"
    ],
    index=0,
    key="navigation_page",
    label_visibility="visible",
)
  
    st.divider()
    st.caption("GROW • NOURISH • THRIVE")



    
# ---------- HOME ----------
if page == "Home":

    left, right = st.columns([1.6, 1], gap="large")

    with left:
        st.markdown("""
        <div class="hero">
          <div class="eyebrow">A THOUGHTFUL APPROACH TO PLANT WELLNESS</div>
          <div class="hero-title">Grow with care.<br>Let every leaf thrive.</div>
          <div class="hero-copy">
          Welcome to your personal plant health studio.
          Explore plant care, learn about common leaf conditions,
          and prepare a leaf image for analysis.
          </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="hero" style="height:100%;display:flex;
        align-items:center;justify-content:center;text-align:center">
          <div>
            <div style="font-size:100px">🪴</div>
            <div class="eyebrow">PLANT HEALTH • MADE SIMPLE</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("### Your plant space")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="panel">
        <div class="panel-kicker">01 · IDENTIFY</div>
        <div class="panel-title">🌿 Leaf analysis</div>
        <div class="panel-copy">
        Upload a leaf image and preview it before AI analysis.
        </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Start Leaf Analysis →", key="home_analysis",
                     use_container_width=True):
            st.session_state.navigation_target = "AI Detection"

            st.rerun()

    with c2:
        st.markdown("""
        <div class="panel">
        <div class="panel-kicker">02 · DISCOVER</div>
        <div class="panel-title">📖 Plant library</div>
        <div class="panel-copy">
        Explore crop categories and common leaf conditions.
        </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explore Plant Library →", key="home_library",
                     use_container_width=True):
            st.session_state.navigation_target = "Plant Library"
            st.rerun()

    with c3:
        st.markdown("""
        <div class="panel">
        <div class="panel-kicker">03 · NURTURE</div>
        <div class="panel-title">🌱 Care guide</div>
        <div class="panel-copy">
        Learn simple care practices for healthier plants.
        </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explore Care Guide →", key="home_care",
                     use_container_width=True):
            st.session_state.navigation_target = "Care Guide"
            st.rerun()

    st.write("")
    a, b = st.columns(2)

    with a:
        st.metric("Saved image records",
                 len(st.session_state.scan_history))

    with b:
        st.success("AI model: Connected")

# ---------- AI DETECTION ----------
elif page == "AI Detection":

    st.markdown(
        '<div class="eyebrow">INTELLIGENT LEAF ANALYSIS</div>',
        unsafe_allow_html=True
    )
    st.title("A closer look at your plant")
    st.write("Upload a clear image of one plant leaf for AI analysis.")

    left, right = st.columns([1.2, 0.8], gap="large")

    with left:
        st.markdown(
            '<div class="panel"><div class="panel-kicker">IMAGE INPUT</div>'
            '<div class="panel-title">Upload your leaf image</div>'
            '<div class="panel-copy">Supported formats: JPG, JPEG and PNG.</div></div>',
            unsafe_allow_html=True
        )

        uploaded = st.file_uploader(
            "Choose a plant leaf image",
            type=["jpg", "jpeg", "png"],
            key="leaf_upload"
        )

        if uploaded is not None:
            try:
                image = Image.open(uploaded).convert("RGB")
                st.image(image, caption="Uploaded plant leaf",
                         use_container_width=True)

                if model_ready:
                    if st.button("Analyse leaf with AI", type="primary"):
                        with st.spinner("Analysing your leaf image..."):
                            resized = image.resize(IMG_SIZE)
                            image_array = np.array(resized, dtype=np.float32)
                            image_array = np.expand_dims(image_array, axis=0)

                            predictions = model.predict(image_array, verbose=0)[0]
                            top_indices = np.argsort(predictions)[::-1][:3]

                            best_index = int(top_indices[0])
                            best_label = class_names[best_index].replace(
                                "___", " - "
                            ).replace("_", " ")

                            top_3 = []
                            for index in top_indices:
                                label = class_names[int(index)].replace(
                                    "___", " - "
                                ).replace("_", " ")
                                score = float(predictions[int(index)]) * 100
                                top_3.append(f"{label}: {score:.2f}%")

                            st.session_state.latest_prediction = {
                                "File": uploaded.name,
                                "Date": datetime.now().strftime(
                                    "%d %b %Y, %I:%M %p"
                                ),
                                "Prediction": best_label,
                                "Confidence": round(
                                    float(predictions[best_index]) * 100, 2
                                ),
                                "Top 3 Predictions": " | ".join(top_3)
                            }

                    result = st.session_state.get("latest_prediction")

                    if result and result["File"] == uploaded.name:
                        st.markdown("---")
                        st.subheader("🌿 AI Analysis Result")
                        st.success(
                            f"Predicted category: {result['Prediction']}"
                        )
                        st.metric(
                            "Model confidence",
                            f"{result['Confidence']:.2f}%"
                        )
                        st.caption(
                            "This is a model prediction, not a confirmed "
                            "plant disease diagnosis."
                        )

                        st.subheader("Top 3 predictions")
                        for prediction in result["Top 3 Predictions"].split(" | "):
                            st.write(prediction)
                                                   # ---------- DOWNLOAD PDF REPORT ----------

                        pdf_predictions = []

                        for item in result["Top 3 Predictions"].split(" | "):
                            name, score = item.rsplit(": ", 1)
                            pdf_predictions.append(
                                (name, float(score.replace("%", "")))
                            )

                        pdf_file = create_scan_report(
                            result["Prediction"],
                            result["Confidence"],
                            pdf_predictions
                        )

                        st.download_button(
                            label="📄 Download Scan Report (PDF)",
                            data=pdf_file,
                            file_name="LeafCare_AI_Scan_Report.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        ) 

                        if st.button("Save scan to history"):
                            record = {
                                "File": result["File"],
                                "Date": result["Date"],
                                "Prediction": result["Prediction"],
                                "Confidence": result["Confidence"],
                                "Top 3 Predictions": result["Top 3 Predictions"]
                            }

                            if record not in st.session_state.scan_history:
                                st.session_state.scan_history.append(record)
                                st.success("Scan saved successfully!")
                            else:
                                st.info("This scan is already saved.")

                else:
                    st.error("AI model is not available. Check the model files.")

            except Exception as exc:
                st.error(f"Unable to analyse this image: {exc}")

    with right:
        st.markdown("""
        <div class="panel">
          <div class="panel-kicker">BEFORE YOU BEGIN</div>
          <div class="panel-title">For a clearer image</div>
          <div class="panel-copy">
          ☀️ Use even natural lighting.<br><br>
          🍃 Keep the leaf in focus.<br><br>
          📷 Photograph one leaf where possible.<br><br>
          🌱 Avoid blur and heavy shadows.
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "The model recognises categories from its 38 training classes. "
            "Results for unfamiliar images may be unreliable."
        )



# ---------- PLANT LIBRARY ----------
elif page == "Plant Library":
    st.markdown('<div class="eyebrow">EXPLORE THE GREEN WORLD</div>', unsafe_allow_html=True)
    st.title("Plant library")
    st.write("Browse the crop categories planned for this project.")
    search = st.text_input("Search crops", placeholder="Try Apple, Corn or Tomato")
    crops = [
        ("Apple", "🍎", "Apple leaf conditions"),
        ("Corn", "🌽", "Corn leaf conditions"),
        ("Tomato", "🍅", "Tomato leaf conditions"),
        ("Potato", "🥔", "Potato leaf conditions"),
        ("Grape", "🍇", "Grape leaf conditions"),
        ("Pepper", "🫑", "Pepper leaf conditions"),
    ]
    matches = [item for item in crops if search.lower() in item[0].lower()]
    cols = st.columns(3)
    if not matches:
        st.info("No crop matches that search.")
    for i, (name, emoji, desc) in enumerate(matches):
        with cols[i % 3]:
            st.markdown(f'<div class="panel" style="margin-bottom:16px"><div style="font-size:38px">{emoji}</div><div class="panel-title">{name}</div><div class="panel-copy">{desc}</div></div>', unsafe_allow_html=True)

# ---------- CARE GUIDE ----------
elif page == "Care Guide":
    st.markdown('<div class="eyebrow">SMALL HABITS, HEALTHIER PLANTS</div>', unsafe_allow_html=True)
    st.title("The plant care guide")
    st.write("General reminders; exact needs depend on the plant species and growing conditions.")
    tips = [
        ("💧", "Water mindfully", "Check soil moisture before watering. Avoid constantly waterlogged soil."),
        ("☀️", "Find suitable light", "Check whether your plant needs direct sun or bright indirect light."),
        ("🪴", "Choose suitable soil", "Use a growing medium with drainage appropriate for the plant."),
        ("🍃", "Check leaves", "Look for changes in colour, spots or wilting over time."),
        ("🧼", "Clean tools", "Clean gardening tools between plants to reduce spread of plant problems."),
        ("🌬️", "Allow airflow", "Avoid overcrowding plants and allow suitable air circulation."),
    ]
    for start in range(0, len(tips), 2):
        cols = st.columns(2)
        for col, (emoji, title, desc) in zip(cols, tips[start:start+2]):
            with col:
                st.markdown(f'<div class="panel" style="margin-bottom:16px"><div style="font-size:30px">{emoji}</div><div class="panel-title">{title}</div><div class="panel-copy">{desc}</div></div>', unsafe_allow_html=True)

# ---------- SCAN HISTORY ----------
elif page == "Scan History":
    st.markdown('<div class="eyebrow">YOUR RECENT ACTIVITY</div>', unsafe_allow_html=True)
    st.title("Scan history")
    st.caption("These records last for the current app session only.")
    if st.session_state.scan_history:
        df = pd.DataFrame(st.session_state.scan_history)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download history CSV", df.to_csv(index=False), "leafcare_history.csv", "text/csv")
        if st.button("Clear session history"):
            st.session_state.scan_history = []
            st.rerun()
    else:
        st.info("No saved image records yet. Visit AI Detection to add one.")

# ---------- ABOUT ----------
elif page == "About":
    st.markdown('<div class="eyebrow">OUR PURPOSE</div>', unsafe_allow_html=True)
    st.title("About LeafCare AI")
    st.markdown("""
    <div class="hero">
      <div class="hero-title" style="font-size:40px">Technology for a greener tomorrow.</div>
      <div class="hero-copy">LeafCare AI is a college mini-project exploring how
      deep learning can support plant leaf disease-category identification
      through image analysis.</div>
      <div class="eyebrow">PYTHON • STREAMLIT • TENSORFLOW • CNN</div>
    </div>
    """, unsafe_allow_html=True)
    st.subheader("Our approach")
    st.write("The goal is to make plant-health information easier to explore through a simple interface. Model predictions will be enabled only after the dataset labels and trained model are verified.")

st.divider()
st.markdown("<div style='text-align:center;color:#829084;font-size:12px'>LEAFCARE AI · GROW WITH CARE · 🌿</div>", unsafe_allow_html=True)
