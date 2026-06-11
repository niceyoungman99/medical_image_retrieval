import uuid
from pathlib import Path
import torch
import pandas as pd
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch.nn.functional as F
import joblib

from app.models import TripletNet
from app.paths import APP_DATA_DIR, MODEL_PATH, TEMP_UPLOADS_DIR
from app.transforms import val_test_transform


EMBEDDINGS_PATH = APP_DATA_DIR / "triplet_embeddings.npy"
METADATA_PATH = APP_DATA_DIR / "triplet_metadata.csv"
PCA_PATH = APP_DATA_DIR / "triplet_pca.joblib"
EMBEDDING_2D_PATH = APP_DATA_DIR / "triplet_embedding_2d.csv"
UMAP_PATH = APP_DATA_DIR / "triplet_umap.joblib"
UMAP_2D_PATH = APP_DATA_DIR / "triplet_umap_2d.csv"

TEMP_UPLOADS_DIR.mkdir(exist_ok=True)
REQUIRED_INDEX_FILES = [
    EMBEDDINGS_PATH,
    METADATA_PATH,
    PCA_PATH,
    EMBEDDING_2D_PATH,
    UMAP_PATH,
    UMAP_2D_PATH,
]

EMBEDDING_DIM = 256

class_names = {
    0: "normal",
    1: "cardiomegaly",
    2: "lung",
    3: "spine",
    4: "other"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="MedImage Retrieval Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = TripletNet(embedding_dim=EMBEDDING_DIM).to(device)
state_dict = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state_dict)
model.eval()

missing_index_files = [str(path) for path in REQUIRED_INDEX_FILES if not path.exists()]
if missing_index_files:
    missing = "\n".join(missing_index_files)
    raise RuntimeError(
        "Search index files are missing. Run `python -m app.build_triplet_index` "
        f"from the project root before starting the backend.\nMissing files:\n{missing}"
    )

triplet_embeddings = np.load(EMBEDDINGS_PATH).astype("float32")
metadata = pd.read_csv(METADATA_PATH)
embedding_2d = pd.read_csv(EMBEDDING_2D_PATH)
pca = joblib.load(PCA_PATH)

umap_model = joblib.load(UMAP_PATH)
umap_2d = pd.read_csv(UMAP_2D_PATH)

def image_to_embedding(image_path: str) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    tensor = val_test_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model.forward_once(tensor)
        embedding = F.normalize(embedding, dim=1)

    return embedding.cpu().numpy().astype("float32")[0]


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "MedImage Retrieval Backend is running",
        "available_modes": ["triplet"]
    }


@app.post("/search")
async def search(
    file: UploadFile = File(...),
    mode: str = Form("triplet"),
    top_k: int = Form(5)
):
    if mode != "triplet":
        return JSONResponse(
            status_code=400,
            content={"error": "Сейчас доступен только режим triplet. Teacher-based добавим позже."}
        )

    file_ext = Path(file.filename or "").suffix
    if file_ext == "":
        file_ext = ".png"

    query_filename = f"{uuid.uuid4().hex}{file_ext}"
    query_path = TEMP_UPLOADS_DIR / query_filename

    with open(query_path, "wb") as f:
        f.write(await file.read())

    query_embedding = image_to_embedding(query_path)

    similarities = np.dot(triplet_embeddings, query_embedding)
    top_indices = np.argsort(-similarities)[:top_k]

    query_2d = pca.transform(query_embedding.reshape(1, -1))[0]

    query_umap_2d = umap_model.transform(query_embedding.reshape(1, -1))[0]

    results = []

    for rank, idx in enumerate(top_indices, start=1):
        row = metadata.iloc[int(idx)]
        label = int(row["class"])

        results.append({
            "rank": rank,
            "index": int(idx),
            "uid": str(row["uid"]),
            "image_path": str(row["image_path"]),
            "class_id": label,
            "class_name": class_names.get(label, "unknown"),
            "similarity": float(similarities[idx])
        })

    neighbors_2d = []

    neighbors_umap_2d = []

    for idx in top_indices:
        row = umap_2d.iloc[int(idx)]
        label = int(row["class"])

        neighbors_umap_2d.append({
            "index": int(idx),
            "uid": str(row["uid"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "class_id": label,
            "class_name": class_names.get(label, "unknown")
        })

    for idx in top_indices:
        row = embedding_2d.iloc[int(idx)]
        label = int(row["class"])

        neighbors_2d.append({
            "index": int(idx),
            "uid": str(row["uid"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "class_id": label,
            "class_name": class_names.get(label, "unknown")
        })

    return {
        "mode": mode,
        "top_k": top_k,
        "query_path": str(query_path),
        "query_2d": {
            "x": float(query_2d[0]),
            "y": float(query_2d[1])
        },
        "results": results,
        "neighbors_2d": neighbors_2d,
        "query_umap_2d": {
        "x": float(query_umap_2d[0]),
        "y": float(query_umap_2d[1])
    },
    "neighbors_umap_2d": neighbors_umap_2d
    }


@app.get("/embedding-map")
def get_embedding_map():
    points = []

    for _, row in embedding_2d.iterrows():
        label = int(row["class"])
        points.append({
            "uid": str(row["uid"]),
            "image_path": str(row["image_path"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "class_id": label,
            "class_name": class_names.get(label, "unknown")
        })

    return {
        "points": points
    }

@app.get("/embedding-map-umap")
def get_embedding_map_umap():
    points = []

    for _, row in umap_2d.iterrows():
        label = int(row["class"])
        points.append({
            "uid": str(row["uid"]),
            "image_path": str(row["image_path"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "class_id": label,
            "class_name": class_names.get(label, "unknown")
        })

    return {
        "points": points
    }
