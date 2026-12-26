
# ♻️ EcoSort AI
### AI-Powered Waste Classification and Smart Disposal Assistant

EcoSort AI is an AI-powered waste classification application that identifies different types of waste from images and provides smart disposal recommendations.

## 🚀 Features

- **AI Waste Classification:** Classifies waste into six categories.
- **Image Upload:** Upload an image for waste detection.
- **Live Camera:** Capture waste images directly.
- **Top Predictions:** Displays the top three model predictions.
- **Smart Bin Recommendation:** Suggests an appropriate disposal method.
- **Grad-CAM Explainability:** Visualizes the image regions influencing the prediction.
- **Voice Assistant:** Provides disposal guidance in English, Hindi and Marathi.
- **Scan History:** Stores previous classification results.
- **Analytics Dashboard:** Displays scan statistics and category distribution.

## 🗂️ Waste Categories

1. Cardboard
2. Glass
3. Metal
4. Paper
5. Plastic
6. Trash

## 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- Streamlit
- Pandas
- Pillow
- Grad-CAM
- gTTS

## 📁 Project Structure

```text
EcoSort-AI/
│
├── app.py
├── app_backup.py
├── train_resnet.py
├── evaluate_resnet.py
├── history_manager.py
├── gradcam.py
├── voice_assistant.py
├── recycling_finder.py
├── requirements.txt
├── README.md
│
├── models/
│   └── ecosort_resnet18.pth
│
├── dataset/
│   └── split/
│       ├── train/
│       ├── validation/
│       └── test/
│
└── scan_history.csv
```

*Update the model filename and folder structure above if they differ in your project.*

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd EcoSort-AI
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## 🧠 AI Model

EcoSort AI uses a fine-tuned ResNet18 image classification model based on PyTorch.

The model predicts one of six waste categories and provides confidence scores and disposal recommendations.

## 🎯 Project Objective

To make waste segregation easier through artificial intelligence, image classification and accessible disposal guidance.

## 👩‍💻 Developed As

An Artificial Intelligence and Data Science project for practical machine learning application development.

---

**EcoSort AI — Making Waste Segregation Smarter! ♻️**

## 📸 Application Screenshots

### Home Dashboard
![EcoSort AI Dashboard](screenshots/dashboard.png)

### AI Waste Scanner
![Waste Scanner](screenshots/waste_scanner.png)