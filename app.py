
import streamlit as st
import torch
import torch.nn as nn
import pandas as pd

from torchvision import models, transforms
from PIL import Image, UnidentifiedImageError
from pathlib import Path

from history_manager import save_scan, load_history
from gradcam import generate_gradcam
from voice_assistant import get_voice_text, generate_voice_audio


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="EcoSort AI | Smart Waste Intelligence",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Supports common improved-model filenames.
MODEL_CANDIDATES = [
    MODEL_DIR / "ecosort_resnet18_improved.pth",
    MODEL_DIR / "improved_resnet18.pth",
    MODEL_DIR / "ecosort_resnet18.pth"
]

MODEL_PATH = next(
    (path for path in MODEL_CANDIDATES if path.exists()),
    MODEL_CANDIDATES[0]
)


# ==========================================================
# 2. PROFESSIONAL UI STYLING
# ==========================================================

st.markdown("""
<style>

.stApp {
    background: #f4f8f5;
    color: #183b2b;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #103d2b, #176b45);
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

[data-testid="stSidebar"] .stRadio label {
    font-weight: 600;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #176b45;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e1eee5;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 4px 15px rgba(24, 70, 45, 0.05);
}

[data-testid="stMetricLabel"] {
    color: #647b6c;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #176b45;
    font-weight: 800;
}

div.stButton > button {
    border-radius: 11px;
    min-height: 43px;
    font-weight: 650;
    border: 1px solid #d7e8dc;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #176b45, #269b65);
    color: white;
    border: none;
}

div.stButton > button:hover {
    border-color: #23865a;
    color: #176b45;
}

[data-testid="stFileUploader"] {
    background: #ffffff;
    padding: 12px;
    border-radius: 14px;
    border: 1px dashed #a8cdb5;
}

[data-testid="stCameraInput"] {
    background: #ffffff;
    padding: 12px;
    border-radius: 14px;
}

[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
}

.welcome {
    background: linear-gradient(115deg, #103d2b, #176b45 65%, #2a9b65);
    padding: 34px;
    border-radius: 22px;
    color: white;
    margin: 12px 0 25px 0;
    box-shadow: 0 10px 25px rgba(20, 85, 52, 0.14);
}

.welcome h1 {
    color: white !important;
    font-size: 36px;
    margin-bottom: 10px;
}

.welcome p {
    color: #e3f5e9 !important;
    font-size: 16px;
}

.section-heading {
    color: #176b45;
    font-size: 23px;
    font-weight: 750;
    margin: 20px 0 12px 0;
}

.feature {
    background: white;
    border: 1px solid #e2eee5;
    padding: 22px;
    border-radius: 17px;
    min-height: 155px;
    box-shadow: 0 4px 15px rgba(24, 70, 45, 0.04);
}

.feature h3 {
    color: #176b45;
    font-size: 19px;
}

.feature p {
    color: #687c70;
    font-size: 14px;
}

.small-note {
    color: #75877b;
    font-size: 13px;
}

.footer {
    text-align: center;
    padding: 22px 5px;
    color: #718277;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. WASTE CATEGORY INFORMATION
# ==========================================================

smart_bin_info = {
    "cardboard": {
        "bin": "Dry Waste / Paper Recycling",
        "instruction": "Flatten cardboard and keep it clean and dry.",
        "icon": "📦"
    },
    "glass": {
        "bin": "Glass Recycling",
        "instruction": "Empty and rinse glass. Handle broken glass carefully.",
        "icon": "🍾"
    },
    "metal": {
        "bin": "Dry Waste / Metal Recycling",
        "instruction": "Empty and rinse metal containers before disposal.",
        "icon": "🥫"
    },
    "paper": {
        "bin": "Dry Waste / Paper Recycling",
        "instruction": "Keep paper clean and dry. Avoid oily or food-contaminated paper.",
        "icon": "📄"
    },
    "plastic": {
        "bin": "Dry Waste / Plastic Recycling",
        "instruction": "Empty and rinse plastic. Check local recycling rules.",
        "icon": "🧴"
    },
    "trash": {
        "bin": "Residual / General Waste",
        "instruction": "Dispose of this item according to local municipal rules.",
        "icon": "🗑️"
    }
}


# ==========================================================
# 4. IMAGE TRANSFORMATION
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================================
# 5. LOAD TRAINED RESNET18 MODEL
# ==========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Improved model file was not found. "
            "Check the filename inside your models folder."
        )

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu"
        )

    if not isinstance(checkpoint, dict):
        raise ValueError("Unexpected model checkpoint format.")

    if "classes" not in checkpoint:
        raise ValueError("Model checkpoint has no classes information.")

    if "model_state_dict" not in checkpoint:
        raise ValueError("Model checkpoint has no model_state_dict.")

    classes = checkpoint["classes"]

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, classes


# ==========================================================
# 6. HELPER FUNCTIONS
# ==========================================================

def get_confidence_status(confidence):

    if confidence >= 80:
        return "High", "🟢"
    elif confidence >= 60:
        return "Medium", "🟡"
    else:
        return "Low", "🔴"


def clear_scan_result():
    st.session_state.pop("scan_result", None)


def prepare_history():

    history = load_history()

    if not history:
        return pd.DataFrame()

    df = pd.DataFrame(history)

    df["confidence"] = pd.to_numeric(
        df["confidence"],
        errors="coerce"
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    return df


# ==========================================================
# 7. SIDEBAR
# ==========================================================

st.sidebar.markdown("""
<div style="padding:8px 0 18px 0;">
    <div style="font-size:38px;">♻️</div>
    <h1 style="color:white;font-size:27px;margin:0;">
        EcoSort AI
    </h1>
    <p style="color:#cde9d6;font-size:12px;">
        SMART WASTE INTELLIGENCE
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Home Dashboard",
        "AI Waste Scanner",
        "Scan History & Analytics",
        "About Project"
    ],
    key="main_navigation"
)

st.sidebar.divider()

st.sidebar.markdown("""
### ♻️ Waste Categories

📦 Cardboard

🍾 Glass

🥫 Metal

📄 Paper

🧴 Plastic

🗑️ Trash
""")

st.sidebar.divider()

st.sidebar.caption("AI-powered waste management")
st.sidebar.caption("EcoSort AI | 2026")


# ==========================================================
# 8. HOME DASHBOARD
# ==========================================================

if page == "Home Dashboard":

    st.markdown("""
    <div class="welcome">
        <div style="font-size:14px;letter-spacing:2px;">
            SMART WASTE INTELLIGENCE PLATFORM
        </div>
        <h1>Welcome to EcoSort AI 🌍</h1>
        <p>
            Identify waste with artificial intelligence,
            discover responsible disposal methods and
            monitor your waste classification activity.
        </p>
    </div>
    """, unsafe_allow_html=True)

    df = prepare_history()

    if not df.empty:

        total_scans = len(df)

        recyclable_categories = [
            "cardboard", "glass", "metal", "paper", "plastic"
        ]

        recyclable_count = df[
            df["category"].str.lower().isin(recyclable_categories)
        ].shape[0]

        general_waste = df[
            df["category"].str.lower() == "trash"
        ].shape[0]

        average_confidence = df["confidence"].mean()

    else:

        total_scans = 0
        recyclable_count = 0
        general_waste = 0
        average_confidence = None

    st.markdown(
        '<div class="section-heading">Your Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("📸 Total Scans", total_scans)
    c2.metric("♻️ Potentially Recyclable", recyclable_count)
    c3.metric("🗑️ General Waste", general_waste)

    c4.metric(
        "🎯 Average Confidence",
        f"{average_confidence:.1f}%"
        if pd.notna(average_confidence)
        else "N/A"
    )

    st.divider()

    st.markdown(
        '<div class="section-heading">Explore EcoSort AI</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:

        st.markdown("""
        <div class="feature">
            <h3>📸 AI Waste Scanner</h3>
            <p>Scan waste using an uploaded image or your camera.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Waste Scanner →",
            key="home_scanner",
            use_container_width=True,
            on_click=lambda: st.session_state.update(
                {"main_navigation": "AI Waste Scanner"}
            )
        )

    with b:

        st.markdown("""
        <div class="feature">
            <h3>📊 Analytics Centre</h3>
            <p>Explore your waste categories and previous scans.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "View Analytics →",
            key="home_analytics",
            use_container_width=True,
            on_click=lambda: st.session_state.update(
                {"main_navigation": "Scan History & Analytics"}
            )
        )

    with c:

        st.markdown("""
        <div class="feature">
            <h3>🌱 Smart Disposal</h3>
            <p>Get recommendations for responsible waste disposal.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Start Classification →",
            key="home_disposal",
            use_container_width=True,
            on_click=lambda: st.session_state.update(
                {"main_navigation": "AI Waste Scanner"}
            )
        )

    st.divider()

    st.markdown(
        '<div class="section-heading">Waste Classification Insights</div>',
        unsafe_allow_html=True
    )

    if not df.empty:

        category_counts = df["category"].value_counts()

        chart1, chart2 = st.columns(2)

        with chart1:

            st.markdown("#### Category Distribution")

            st.bar_chart(category_counts)

        with chart2:

            st.markdown("#### Category Summary")

            summary = category_counts.rename(
                "Number of Scans"
            ).rename_axis("Category").reset_index()

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info(
            "Your analytics will appear here after your first scan."
        )

    st.divider()

    st.markdown(
        '<div class="section-heading">Recent Activity</div>',
        unsafe_allow_html=True
    )

    if not df.empty:

        st.dataframe(
            df.sort_values(
                "date",
                ascending=False
            ).head(5),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No scans recorded yet.")

    st.markdown("""
    <div class="footer">
        ♻️ EcoSort AI<br>
        Identify • Classify • Dispose Responsibly
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# 9. AI WASTE SCANNER
# ==========================================================

elif page == "AI Waste Scanner":

    st.markdown(
        '<div class="section-heading">📸 Advanced AI Waste Scanner</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a waste image or capture a photo directly "
        "to get an AI classification."
    )

    upload_col, camera_col = st.columns(2)

    with upload_col:

        uploaded_file = st.file_uploader(
            "Upload Waste Image",
            type=["jpg", "jpeg", "png"],
            key="waste_upload",
            on_change=clear_scan_result
        )

    with camera_col:

        camera_file = st.camera_input(
            "Capture Waste Image",
            key="waste_camera",
            on_change=clear_scan_result
        )

    selected_file = (
        camera_file if camera_file is not None
        else uploaded_file
    )

    if selected_file is not None:

        try:

            image = Image.open(selected_file).convert("RGB")

            if image.width < 50 or image.height < 50:
                st.error("Please select a larger, clearer image.")

            elif image.width > 10000 or image.height > 10000:
                st.error("The image dimensions are too large.")

            else:

                st.image(
                    image,
                    caption="Selected Waste Image",
                    width=380
                )

                if st.button(
                    "🔍 Analyse Waste Image",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "AI is analysing your image..."
                        ):

                            model, classes = load_model()

                            input_tensor = transform(
                                image
                            ).unsqueeze(0)

                            with torch.no_grad():

                                outputs = model(input_tensor)

                                probabilities = torch.softmax(
                                    outputs,
                                    dim=1
                                )[0]

                            predicted_index = torch.argmax(
                                probabilities
                            ).item()

                            predicted_class = classes[predicted_index]

                            confidence = (
                                probabilities[predicted_index].item()
                                * 100
                            )

                            top_values, top_indices = torch.topk(
                                probabilities,
                                min(3, len(classes))
                            )

                            top_predictions = []

                            for value, index in zip(
                                top_values.tolist(),
                                top_indices.tolist()
                            ):

                                top_predictions.append({
                                    "Category": classes[index],
                                    "Confidence (%)": round(
                                        value * 100, 2
                                    )
                                })

                            save_scan(
                                predicted_class,
                                confidence
                            )

                            st.session_state["scan_result"] = {
                                "category": predicted_class,
                                "confidence": confidence,
                                "image": image,
                                "input_tensor": input_tensor,
                                "top_predictions": top_predictions
                            }

                    except Exception as error:

                        st.error(f"Prediction error: {error}")

        except (
            UnidentifiedImageError,
            OSError,
            ValueError
        ):

            st.error(
                "Unable to read this image. "
                "Please upload a valid JPG or PNG."
            )

    # SHOW CLASSIFICATION RESULT

    result = st.session_state.get("scan_result")

    if result is not None:

        predicted_class = result["category"]
        confidence = result["confidence"]
        image = result["image"]
        input_tensor = result["input_tensor"]

        st.divider()

        st.markdown(
            '<div class="section-heading">🎯 Classification Result</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns(2)

        status, status_icon = get_confidence_status(confidence)

        with left:

            st.success(
                f"Predicted Category: {predicted_class.upper()}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(
                min(1.0, max(0.0, confidence / 100))
            )

            st.write(
                f"{status_icon} **{status} Confidence**"
            )

            if confidence < 60:

                st.warning(
                    "The model is uncertain about this image. "
                    "Try another clear image and verify the result manually."
                )

            st.caption(
                "Confidence is the model's softmax score, "
                "not a guarantee that the prediction is correct."
            )

        with right:

            st.subheader("Top 3 Predictions")

            st.dataframe(
                pd.DataFrame(result["top_predictions"]),
                use_container_width=True,
                hide_index=True
            )

        # SMART BIN

        st.divider()

        st.markdown(
            '<div class="section-heading">🗑️ Smart Bin Recommendation</div>',
            unsafe_allow_html=True
        )

        if predicted_class in smart_bin_info:

            information = smart_bin_info[predicted_class]

            st.success(
                f"{information['icon']} Recommended Bin: "
                f"{information['bin']}"
            )

            st.info(information["instruction"])

            st.caption(
                "Accepted materials and bin colours vary "
                "according to local municipal rules."
            )

        # GRAD-CAM

        st.divider()

        st.markdown(
            '<div class="section-heading">🧠 AI Explainability</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Grad-CAM highlights image regions that influenced "
            "the model's prediction."
        )

        try:

            model, classes = load_model()

            heatmap, overlay = generate_gradcam(
                model,
                input_tensor,
                classes.index(predicted_class),
                image
            )

            cam1, cam2 = st.columns(2)

            with cam1:

                st.image(
                    image,
                    caption="Original Image",
                    use_container_width=True
                )

            with cam2:

                st.image(
                    overlay,
                    caption="Grad-CAM Overlay",
                    use_container_width=True
                )

            with st.expander("View Separate Heatmap"):

                st.image(
                    heatmap,
                    caption="Grad-CAM Heatmap",
                    use_container_width=True
                )

        except Exception as error:

            st.warning(f"Grad-CAM error: {error}")

        # VOICE ASSISTANT

        st.divider()

        st.markdown(
            '<div class="section-heading">🌍 Voice Assistant</div>',
            unsafe_allow_html=True
        )

        language = st.selectbox(
            "Select language",
            ["English", "Hindi", "Marathi"],
            key="voice_language"
        )

        if st.button(
            "🔊 Generate Voice Instructions",
            key="generate_voice"
        ):

            try:

                voice_text = get_voice_text(
                    predicted_class,
                    language
                )

                st.info(voice_text)

                audio_data = generate_voice_audio(
                    predicted_class,
                    language
                )

                st.audio(
                    audio_data,
                    format="audio/mp3"
                )

            except Exception as error:

                st.error(
                    f"Voice assistant error: {error}"
                )


# ==========================================================
# 10. SCAN HISTORY & ANALYTICS
# ==========================================================

elif page == "Scan History & Analytics":

    st.markdown(
        '<div class="section-heading">📊 Analytics Centre</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Monitor your waste classification activity."
    )

    df = prepare_history()

    if df.empty:

        st.info(
            "No scan history available. Start scanning first."
        )

    else:

        recyclable_categories = [
            "cardboard", "glass", "metal", "paper", "plastic"
        ]

        recyclable_count = df[
            df["category"].str.lower().isin(recyclable_categories)
        ].shape[0]

        general_waste = df[
            df["category"].str.lower() == "trash"
        ].shape[0]

        average_confidence = df["confidence"].mean()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Scans", len(df))
        c2.metric("Potentially Recyclable", recyclable_count)
        c3.metric("General Waste", general_waste)

        c4.metric(
            "Average Confidence",
            f"{average_confidence:.2f}%"
            if pd.notna(average_confidence)
            else "N/A"
        )

        st.divider()

        st.subheader("Waste Category Distribution")

        st.bar_chart(df["category"].value_counts())

        st.divider()

        st.subheader("Scan History")

        st.dataframe(
            df.sort_values(
                "date",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Scan History",
            data=csv_data,
            file_name="ecosort_scan_history.csv",
            mime="text/csv"
        )

        st.caption(
            "Potentially recyclable counts are classifications, "
            "not verified recycling outcomes or measured environmental savings."
        )


# ==========================================================
# 11. ABOUT PROJECT
# ==========================================================

elif page == "About Project":

    st.markdown(
        '<div class="section-heading">ℹ️ About EcoSort AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    EcoSort AI is an artificial intelligence-based waste
    classification and smart waste management application.

    It uses a trained ResNet18 deep learning model to
    identify six categories of waste.
    """)

    st.divider()

    st.subheader("Waste Categories")

    categories = [
        "📦 Cardboard",
        "🍾 Glass",
        "🥫 Metal",
        "📄 Paper",
        "🧴 Plastic",
        "🗑️ Trash"
    ]

    for category in categories:
        st.write(category)

    st.divider()

    st.subheader("Project Features")

    st.markdown("""
    - AI Waste Classification
    - Improved ResNet18 Model
    - Image Upload
    - Live Camera Capture
    - Prediction Confidence Indicator
    - Top 3 Predictions
    - Smart Bin Recommendation
    - Scan History and Analytics
    - Grad-CAM AI Explainability
    - English, Hindi and Marathi Voice Assistant
    - Professional Dashboard
    """)

    st.divider()

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - Streamlit
    - PyTorch
    - ResNet18
    - Pandas
    - Pillow
    - Grad-CAM
    - gTTS
    """)


# ==========================================================
# 12. FOOTER
# ==========================================================

st.markdown("""
<div class="footer">
    ♻️ <b>EcoSort AI</b><br>
    Smart Waste Intelligence Platform<br>
    Identify • Classify • Dispose Responsibly
</div>
""", unsafe_allow_html=True)
