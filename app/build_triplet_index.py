import os
import sys
import torch
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.decomposition import PCA
import joblib
import umap

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models import TripletNet
from app.transforms import val_test_transform


ROOT_DIR = r"C:\Users\Oresh\medical_image_retrieval"
CSV_PATH = os.path.join(ROOT_DIR, "data", "test_items.csv")
MODEL_PATH = os.path.join(ROOT_DIR, r"best_triplet_model_exp_2_2.pth")

OUTPUT_DIR = os.path.join(ROOT_DIR, r"app_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EMBEDDINGS_PATH = os.path.join(OUTPUT_DIR, "triplet_embeddings.npy")
METADATA_PATH = os.path.join(OUTPUT_DIR, "triplet_metadata.csv")
PCA_PATH = os.path.join(OUTPUT_DIR, "triplet_pca.joblib")
EMBEDDING_2D_PATH = os.path.join(OUTPUT_DIR, "triplet_embedding_2d.csv")

UMAP_PATH = os.path.join(OUTPUT_DIR, "triplet_umap.joblib")
UMAP_2D_PATH = os.path.join(OUTPUT_DIR, "triplet_umap_2d.csv")

EMBEDDING_DIM = 256
BATCH_SIZE = 32

class EmbeddingDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")

        if self.transform:
            img = self.transform(img)

        label = int(row["class"])
        return img, label


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    df = pd.read_csv(CSV_PATH)
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    dataset = EmbeddingDataset(df, transform=val_test_transform)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    model = TripletNet(embedding_dim=EMBEDDING_DIM).to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Extracting triplet embeddings"):
            images = images.to(device)
            embeddings = model.forward_once(images)
            embeddings = F.normalize(embeddings, dim=1)

            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels.cpu())

    embeddings = torch.cat(all_embeddings, dim=0).numpy().astype("float32")
    labels = torch.cat(all_labels, dim=0).numpy()

    np.save(EMBEDDINGS_PATH, embeddings)

    df["class"] = labels
    df.to_csv(METADATA_PATH, index=False)

    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(embeddings)

    joblib.dump(pca, PCA_PATH)

    emb2d_df = df.copy()
    emb2d_df["x"] = coords_2d[:, 0]
    emb2d_df["y"] = coords_2d[:, 1]
    emb2d_df.to_csv(EMBEDDING_2D_PATH, index=False)

    print("Saved:", EMBEDDINGS_PATH)
    print("Saved:", METADATA_PATH)
    print("Saved:", PCA_PATH)
    print("Saved:", EMBEDDING_2D_PATH)

    umap_model = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="cosine",
    random_state=42
    )

    umap_coords_2d = umap_model.fit_transform(embeddings)

    joblib.dump(umap_model, UMAP_PATH)

    umap_2d_df = df.copy()
    umap_2d_df["x"] = umap_coords_2d[:, 0]
    umap_2d_df["y"] = umap_coords_2d[:, 1]
    umap_2d_df.to_csv(UMAP_2D_PATH, index=False)

    print("Saved:", UMAP_PATH)
    print("Saved:", UMAP_2D_PATH)


if __name__ == "__main__":
    main()