import os
import pickle
import numpy as np
from tqdm import tqdm
from deepface import DeepFace

# ===============================
# Dataset Path
# ===============================
DATASET_PATH = "data"

# ===============================
# Collect All Image Paths
# ===============================
filenames = []

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


for dataset_folder in os.listdir(DATASET_PATH):

    dataset_path = os.path.join(DATASET_PATH, dataset_folder)

    if not os.path.isdir(dataset_path):
        continue

    for actor_folder in os.listdir(dataset_path):

        actor_path = os.path.join(dataset_path, actor_folder)

        if not os.path.isdir(actor_path):
            continue

        for image_name in os.listdir(actor_path):

            if image_name.lower().endswith(IMAGE_EXTENSIONS):

                image_path = os.path.join(actor_path, image_name)

                filenames.append(image_path)


print(f"Total Images Found : {len(filenames)}")


# ===============================
# Save Image Paths
# ===============================
with open("filenames.pkl", "wb") as f:
    pickle.dump(filenames, f)


# ===============================
# Feature Extraction
# ===============================
def feature_extractor(image_path):

    try:

        embedding = DeepFace.represent(
            img_path=image_path,
            model_name="ArcFace",
            detector_backend="skip",  
            enforce_detection=False
        )

        return np.array(embedding[0]["embedding"])

    except Exception as e:

        print(f"❌ Failed : {image_path}")
        print(e)

        return None


# ===============================
# Generate Embeddings
# ===============================
features = []
valid_filenames = []

for image_path in tqdm(filenames, desc="Extracting Embeddings"):

    embedding = feature_extractor(image_path)

    if embedding is not None:

        features.append(embedding)
        valid_filenames.append(image_path)


# ===============================
# Save Embeddings
# ===============================
with open("embeddings.pkl", "wb") as f:
    pickle.dump(features, f)

with open("filenames.pkl", "wb") as f:
    pickle.dump(valid_filenames, f)


print("\n==============================")
print("✅ Embedding Generation Complete")
print("==============================")
print(f"Total Images     : {len(filenames)}")
print(f"Valid Embeddings : {len(features)}")
print("==============================")