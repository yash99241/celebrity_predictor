import os
import tempfile
import pickle
import cv2
import numpy as np
import streamlit as st
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# Config
# =====================================================

st.set_page_config(
    page_title="Which Bollywood Celebrity Are You?",
    page_icon="🎭",
    layout="wide"
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# =====================================================
# Load Database
# =====================================================

@st.cache_resource
def load_database():
    feature_list = np.array(pickle.load(open("embeddings.pkl", "rb")))
    filenames = pickle.load(open("filenames.pkl", "rb"))
    return feature_list, filenames


feature_list, filenames = load_database()

# =====================================================
# Save Uploaded Image
# =====================================================

def save_uploaded_image(uploaded_image):

    file_path = os.path.join(
        UPLOAD_DIR,
        uploaded_image.name
    )

    with open(file_path, "wb") as f:
        f.write(uploaded_image.getbuffer())

    return file_path

# =====================================================
# Face Detection
# =====================================================

def extract_face(image_path):
    """
    Detect the largest face and save it temporarily.
    """

    try:

        faces = DeepFace.extract_faces(
            img_path=image_path,
            detector_backend="retinaface",
            enforce_detection=True,
            align=True
        )

        if len(faces) == 0:
            return None

        face = max(
            faces,
            key=lambda x: (
                x["facial_area"]["w"]
                * x["facial_area"]["h"]
            )
        )

        face_img = face["face"]

        face_img = (face_img * 255).astype(np.uint8)

        temp = tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        )

        cv2.imwrite(
            temp.name,
            cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)
        )

        return temp.name

    except Exception:
        return None

# =====================================================
# Feature Extraction
# =====================================================

def extract_features(image_path):

    cropped_face = extract_face(image_path)

    if cropped_face is None:
        return None, None

    embedding = DeepFace.represent(
        img_path=cropped_face,
        model_name="ArcFace",
        detector_backend="skip",
        enforce_detection=False
    )

    return np.array(embedding[0]["embedding"]), cropped_face

# =====================================================
# Prediction
# =====================================================

def predict(query_embedding):

    similarity = cosine_similarity(
        query_embedding.reshape(1, -1),
        feature_list
    )[0]

    best_index = np.argmax(similarity)

    return best_index, similarity

# =====================================================
# UI
# =====================================================

st.title("🎭 Which Bollywood Celebrity Are You?")

uploaded_image = st.file_uploader(
    "Upload Your Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_image:

    image_path = save_uploaded_image(uploaded_image)

    with st.spinner("Finding your celebrity..."):

        query_embedding, _ = extract_features(image_path)

        if query_embedding is None:

            st.error("❌ No face detected.")

        else:

            best_index, similarity = predict(query_embedding)

            best_score = similarity[best_index]

            celebrity_path = filenames[best_index]

            celebrity_name = (
                os.path.basename(
                    os.path.dirname(celebrity_path)
                )
                .replace("_", " ")
                .title()
            )

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Your Image")
                st.image(
                    image_path,
                    use_container_width=True
                )

            with col2:

                st.subheader("Your Celebrity Match")

                st.image(
                    celebrity_path,
                    use_container_width=True
                )

                st.success(f"🎭 {celebrity_name}")

                st.metric(
                    "Similarity",
                    f"{best_score * 100:.2f}%"
                )