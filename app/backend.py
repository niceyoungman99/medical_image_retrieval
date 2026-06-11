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

from app.models import TripletNet, encode_teacher_pair, load_teacher_checkpoint
from app.paths import APP_DATA_DIR, MODEL_PATH, TEACHER_MODEL_PATH, TEMP_UPLOADS_DIR
from app.transforms import teacher_eval_transform, val_test_transform


EMBEDDINGS_PATH = APP_DATA_DIR / "triplet_embeddings.npy"
METADATA_PATH = APP_DATA_DIR / "triplet_metadata.csv"
PCA_PATH = APP_DATA_DIR / "triplet_pca.joblib"
EMBEDDING_2D_PATH = APP_DATA_DIR / "triplet_embedding_2d.csv"
UMAP_PATH = APP_DATA_DIR / "triplet_umap.joblib"
UMAP_2D_PATH = APP_DATA_DIR / "triplet_umap_2d.csv"

TEACHER_EMBEDDINGS_PATH = APP_DATA_DIR / "teacher_embeddings.npy"
TEACHER_METADATA_PATH = APP_DATA_DIR / "teacher_metadata.csv"
TEACHER_PCA_PATH = APP_DATA_DIR / "teacher_pca.joblib"
TEACHER_EMBEDDING_2D_PATH = APP_DATA_DIR / "teacher_embedding_2d.csv"
TEACHER_UMAP_PATH = APP_DATA_DIR / "teacher_umap.joblib"
TEACHER_UMAP_2D_PATH = APP_DATA_DIR / "teacher_umap_2d.csv"

TEMP_UPLOADS_DIR.mkdir(exist_ok=True)
REQUIRED_TRIPLET_INDEX_FILES = [
    EMBEDDINGS_PATH,
    METADATA_PATH,
    PCA_PATH,
    EMBEDDING_2D_PATH,
    UMAP_PATH,
    UMAP_2D_PATH,
]
REQUIRED_TEACHER_INDEX_FILES = [
    TEACHER_EMBEDDINGS_PATH,
    TEACHER_METADATA_PATH,
    TEACHER_PCA_PATH,
    TEACHER_EMBEDDING_2D_PATH,
    TEACHER_UMAP_PATH,
    TEACHER_UMAP_2D_PATH,
]

EMBEDDING_DIM = 256

class_names = {
    0: "normal",
    1: "cardiomegaly",
    2: "lung",
    3: "spine",
    4: "other"
}

teacher_class_names = {
    0: "normal",
    1: "abnormal",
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

missing_index_files = [
    str(path)
    for path in REQUIRED_TRIPLET_INDEX_FILES + REQUIRED_TEACHER_INDEX_FILES
    if not path.exists()
]
if missing_index_files:
    missing = "\n".join(missing_index_files)
    raise RuntimeError(
        "Search index files are missing. Run `python -m app.build_triplet_index` "
        "and `python -m app.build_teacher_index` from the project root before "
        f"starting the backend.\nMissing files:\n{missing}"
    )


def load_projection_artifacts(model_path, points_path, fallback_model, fallback_points):
    try:
        projection_model = joblib.load(model_path)
        projection_points = pd.read_csv(points_path)
        return projection_model, projection_points
    except (ImportError, ModuleNotFoundError) as exc:
        print(
            f"Could not load {model_path.name}: {exc}. "
            "Falling back to PCA projection for this map."
        )
        return fallback_model, fallback_points.copy()


model = TripletNet(embedding_dim=EMBEDDING_DIM).to(device)
state_dict = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state_dict)
model.eval()

teacher_model = load_teacher_checkpoint(TEACHER_MODEL_PATH, device=device)

triplet_embeddings = np.load(EMBEDDINGS_PATH).astype("float32")
metadata = pd.read_csv(METADATA_PATH)
embedding_2d = pd.read_csv(EMBEDDING_2D_PATH)
pca = joblib.load(PCA_PATH)

umap_model, umap_2d = load_projection_artifacts(
    UMAP_PATH,
    UMAP_2D_PATH,
    fallback_model=pca,
    fallback_points=embedding_2d,
)

teacher_embeddings = np.load(TEACHER_EMBEDDINGS_PATH).astype("float32")
teacher_metadata = pd.read_csv(TEACHER_METADATA_PATH)
teacher_embedding_2d = pd.read_csv(TEACHER_EMBEDDING_2D_PATH)
teacher_pca = joblib.load(TEACHER_PCA_PATH)
teacher_umap_model, teacher_umap_2d = load_projection_artifacts(
    TEACHER_UMAP_PATH,
    TEACHER_UMAP_2D_PATH,
    fallback_model=teacher_pca,
    fallback_points=teacher_embedding_2d,
)


def image_to_embedding(image_path: str) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    tensor = val_test_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model.forward_once(tensor)
        embedding = F.normalize(embedding, dim=1)

    return embedding.cpu().numpy().astype("float32")[0]


def image_pair_to_teacher_embedding(
    frontal_path: str | Path,
    lateral_path: str | Path,
) -> np.ndarray:
    frontal_image = Image.open(frontal_path).convert("L")
    lateral_image = Image.open(lateral_path).convert("L")

    frontal_tensor = teacher_eval_transform(frontal_image).unsqueeze(0).to(device)
    lateral_tensor = teacher_eval_transform(lateral_image).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = encode_teacher_pair(
            teacher_model,
            frontal_tensor,
            lateral_tensor,
        )
        embedding = F.normalize(embedding, dim=1)

    return embedding.cpu().numpy().astype("float32")[0]


async def save_upload(file: UploadFile, fallback_ext=".png") -> Path:
    file_ext = Path(file.filename or "").suffix or fallback_ext
    query_filename = f"{uuid.uuid4().hex}{file_ext}"
    query_path = TEMP_UPLOADS_DIR / query_filename

    with open(query_path, "wb") as f:
        f.write(await file.read())

    return query_path


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "MedImage Retrieval Backend is running",
        "available_modes": ["triplet", "teacher"]
    }


@app.post("/search")
async def search(
    file: UploadFile = File(...),
    lateral_file: UploadFile | None = File(None),
    mode: str = Form("triplet"),
    top_k: int = Form(5)
):
    if mode not in {"triplet", "teacher"}:
        return JSONResponse(
            status_code=400,
            content={"error": "Доступны режимы: triplet, teacher."}
        )

    query_path = await save_upload(file)
    lateral_path = await save_upload(lateral_file) if lateral_file is not None else query_path

    if mode == "triplet":
        query_embedding = image_to_embedding(query_path)
        index_embeddings = triplet_embeddings
        index_metadata = metadata
        index_embedding_2d = embedding_2d
        index_pca = pca
        index_umap_model = umap_model
        index_umap_2d = umap_2d
        mode_class_names = class_names
    else:
        query_embedding = image_pair_to_teacher_embedding(query_path, lateral_path)
        index_embeddings = teacher_embeddings
        index_metadata = teacher_metadata
        index_embedding_2d = teacher_embedding_2d
        index_pca = teacher_pca
        index_umap_model = teacher_umap_model
        index_umap_2d = teacher_umap_2d
        mode_class_names = teacher_class_names

    similarities = np.dot(index_embeddings, query_embedding)
    top_indices = np.argsort(-similarities)[:top_k]

    query_2d = index_pca.transform(query_embedding.reshape(1, -1))[0]
    query_umap_2d = index_umap_model.transform(query_embedding.reshape(1, -1))[0]

    results = []

    for rank, idx in enumerate(top_indices, start=1):
        row = index_metadata.iloc[int(idx)]
        label = int(row["class_id"] if "class_id" in row else row["class"])
        class_name = str(row.get("class_name", mode_class_names.get(label, "unknown")))

        item = {
            "rank": rank,
            "index": int(idx),
            "uid": str(row["uid"]),
            "image_path": str(row["image_path"]),
            "class_id": label,
            "class_name": class_name,
            "similarity": float(similarities[idx])
        }
        if mode == "teacher":
            item.update({
                "frontal_path": str(row.get("frontal_path", row["image_path"])),
                "lateral_path": str(row.get("lateral_path", "")),
                "case_group": str(row.get("case_group", class_name)),
                "Problems": str(row.get("Problems", "")),
                "MeSH": str(row.get("MeSH", "")),
                "concept_text": str(row.get("concept_text", "")),
                "narrative_text": str(row.get("narrative_text", "")),
            })
        results.append(item)

    neighbors_2d = []

    neighbors_umap_2d = []

    for idx in top_indices:
        row = index_umap_2d.iloc[int(idx)]
        label = int(row["class_id"] if "class_id" in row else row["class"])

        neighbors_umap_2d.append({
            "index": int(idx),
            "uid": str(row["uid"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "class_id": label,
            "class_name": str(row.get("class_name", mode_class_names.get(label, "unknown")))
        })

    for idx in top_indices:
        row = index_embedding_2d.iloc[int(idx)]
        label = int(row["class_id"] if "class_id" in row else row["class"])

        neighbors_2d.append({
            "index": int(idx),
            "uid": str(row["uid"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "class_id": label,
            "class_name": str(row.get("class_name", mode_class_names.get(label, "unknown")))
        })

    return {
        "mode": mode,
        "top_k": top_k,
        "query_path": str(query_path),
        "query_lateral_path": str(lateral_path),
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


def build_map_points(df, mode_class_names):
    points = []

    for _, row in df.iterrows():
        label = int(row["class_id"] if "class_id" in row else row["class"])
        points.append({
            "uid": str(row["uid"]),
            "image_path": str(row["image_path"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "class_id": label,
            "class_name": str(row.get("class_name", mode_class_names.get(label, "unknown")))
        })

    return points


@app.get("/embedding-map")
def get_embedding_map():
    return {
        "points": build_map_points(embedding_2d, class_names)
    }


@app.get("/embedding-map-umap")
def get_embedding_map_umap():
    return {
        "points": build_map_points(umap_2d, class_names)
    }


@app.get("/embedding-map-teacher")
def get_teacher_embedding_map():
    return {
        "points": build_map_points(teacher_embedding_2d, teacher_class_names)
    }


@app.get("/embedding-map-teacher-umap")
def get_teacher_embedding_map_umap():
    return {
        "points": build_map_points(teacher_umap_2d, teacher_class_names)
    }
