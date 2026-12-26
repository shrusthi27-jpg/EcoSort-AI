
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EcoSort AI Dashboard",
    page_icon="♻️",
    layout="wide"
)

# ==========================================
# 2. CUSTOM DASHBOARD CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f2f8f3;
}

.main-title {
    background: linear-gradient(90deg, #087f45, #20b26b);
    padding: 30px;
    border-radius: 15px;
    color: white;
    text-align: center;
}

.main-title h1 {
    color: white;
    font-size: 42px;
}

.main-title p {
    color: white;
    font-size: 17px;
}

.category-card {
    background: white;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #dce9df;
    margin-bottom: 10px;
}

.footer {
    text-align: center;
    color: gray;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD RESNET18 MODEL
# ==========================================

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        "models/ecosort_resnet18.pth",
        map_location="cpu",
        weights_only=True
    )

    classes = checkpoint["classes"]

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, classes


try:
    model, classes = load_model()
    model_loaded = True

except Exception as e:
    model_loaded = False
    st.error(f"Model loading failed: {e}")

# ==========================================
# 4. IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ==========================================
# 5. WASTE RECOMMENDATIONS
# ==========================================

recommendations = {

    "cardboard":
        "Flatten cardboard boxes and keep them dry before recycling.",

    "glass":
        "Keep glass separate. Handle broken glass carefully and follow local recycling rules.",

    "metal":
        "Separate metal cans and containers for metal recycling.",

    "paper":
        "Keep paper clean and dry before sending it for recycling.",

    "plastic":
        "Empty and clean plastic containers before recycling.",

    "trash":
        "Dispose of general waste according to local waste-management rules."
}

# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("♻️ EcoSort AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Waste Classification",
        "About Project"
    ]
)

st.sidebar.markdown("---")

if model_loaded:
    st.sidebar.success("ResNet18 Model Loaded")
else:
    st.sidebar.error("Model Not Available")

st.sidebar.markdown("---")

st.sidebar.caption(
    "Smart Waste Classification Using Deep Learning"
)

# ==========================================
# 7. HOME PAGE
# ==========================================

if page == "Home":

    st.markdown("""
    <div class="main-title">
        <h1>♻️ EcoSort AI</h1>
        <p>Smart Waste Classification Using Artificial Intelligence</p>
        <p>Make waste segregation smarter and easier!</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.subheader("Our Waste Categories")

    categories = [
        ("📦", "Cardboard"),
        ("🍾", "Glass"),
        ("🥫", "Metal"),
        ("📄", "Paper"),
        ("🧴", "Plastic"),
        ("🗑️", "Trash")
    ]

    cols = st.columns(3)

    for i, (emoji, name) in enumerate(categories):

        with cols[i % 3]:

            st.markdown(
                f"""
                <div class="category-card">
                    <h2>{emoji}</h2>
                    <h4>{name}</h4>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.info(
        "Visit Waste Classification to upload a picture "
        "or capture a photo using your camera."
    )

# ==========================================
# 8. WASTE CLASSIFICATION PAGE
# ==========================================

elif page == "Waste Classification":

    st.title("🔍 Waste Classification")

    st.write(
        "Upload a waste image or capture a photo "
        "using your laptop or mobile camera."
    )

    if model_loaded:

        col1, col2 = st.columns(2)

        # Image upload
        with col1:

            st.subheader("📁 Upload Image")

            uploaded_file = st.file_uploader(
                "Choose a waste image",
                type=["jpg", "jpeg", "png"],
                key="upload_image"
            )

        # Camera capture
        with col2:

            st.subheader("📸 Use Camera")

            camera_photo = st.camera_input(
                "Capture waste image",
                key="camera_image"
            )

        # Choose image source
        image_source = (
            camera_photo
            if camera_photo is not None
            else uploaded_file
        )

        if image_source is not None:

            try:

                image = Image.open(
                    image_source
                ).convert("RGB")

                st.divider()

                st.subheader("Selected Image")

                st.image(
                    image,
                    caption="Waste Image",
                    width=350
                )

                # Prediction button
                if st.button(
                    "🔍 Predict Waste Type",
                    type="primary",
                    use_container_width=True
                ):

                    input_tensor = transform(
                        image
                    ).unsqueeze(0)

                    with st.spinner(
                        "AI is analysing your image..."
                    ):

                        with torch.no_grad():

                            outputs = model(input_tensor)

                            probabilities = torch.softmax(
                                outputs,
                                dim=1
                            )[0]

                            confidence, predicted = torch.max(
                                probabilities,
                                dim=0
                            )

                    predicted_class = classes[
                        predicted.item()
                    ]

                    confidence_score = (
                        confidence.item() * 100
                    )

                    st.divider()

                    st.subheader("Prediction Result")

                    st.success(
                        f"Predicted Waste: "
                        f"{predicted_class.title()}"
                    )

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence_score:.2f}%"
                    )

                    st.progress(
                        min(
                            int(confidence_score),
                            100
                        )
                    )

                    if confidence_score < 60:

                        st.warning(
                            "The model has low confidence. "
                            "Try a clearer image with good lighting "
                            "and the waste item centred."
                        )

                    st.subheader(
                        "♻️ Disposal Recommendation"
                    )

                    st.info(
                        recommendations.get(
                            predicted_class.lower(),
                            "Follow local waste disposal guidelines."
                        )
                    )

                    # Show top three predictions
                    st.subheader(
                        "Other Possible Categories"
                    )

                    top_count = min(3, len(classes))

                    top_values, top_indices = torch.topk(
                        probabilities,
                        top_count
                    )

                    for value, index in zip(
                        top_values,
                        top_indices
                    ):

                        st.write(
                            f"{classes[index.item()].title()}: "
                            f"{value.item() * 100:.2f}%"
                        )

            except Exception as e:

                st.error(
                    f"Image processing error: {e}"
                )

        else:

            st.info(
                "Please upload an image or capture a photo "
                "to begin waste classification."
            )

    else:

        st.error(
            "ResNet18 model is not loaded. "
            "Please check the model file."
        )

# ==========================================
# 9. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.title("About EcoSort AI")

    st.write("""
    EcoSort AI is an Artificial Intelligence and
    Deep Learning project developed for smart
    waste classification.

    It uses a ResNet18 image classification model
    trained through transfer learning to identify
    six types of waste.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - PyTorch
    - ResNet18
    - Transfer Learning
    - Computer Vision
    - Streamlit
    - Pillow
    """)

    st.subheader("Project Objectives")

    st.markdown("""
    1. Identify different types of waste.
    2. Support waste segregation.
    3. Provide disposal recommendations.
    4. Encourage responsible recycling.
    """)

    st.subheader("Model Performance")

    st.write(
        "Test accuracy from the current evaluation: "
        "77.60%"
    )

# ==========================================
# 10. FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <p>♻️ EcoSort AI</p>
    <p>Smart Waste Classification Using Deep Learning</p>
    <p>Developed with Python, PyTorch and Streamlit</p>
</div>
""", unsafe_allow_html=True)
