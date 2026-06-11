import os
import requests
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000")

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


def short_text(text, max_len=180):
    text = str(text or "").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def map_endpoint(mode, projection):
    if mode == "teacher" and projection == "umap":
        return "/embedding-map-teacher-umap"
    if mode == "teacher":
        return "/embedding-map-teacher"
    if projection == "umap":
        return "/embedding-map-umap"
    return "/embedding-map"


def build_umap_plot(payload):
    mode = payload["mode"]
    response = requests.get(f"{BACKEND_URL}{map_endpoint(mode, 'umap')}")
    points_payload = response.json()
    points = points_payload["points"]

    df = pd.DataFrame(points)
    label_column = "class_name" if "class_name" in df.columns else "class_id"

    fig, ax = plt.subplots(figsize=(7, 5))

    for class_value in sorted(df[label_column].unique()):
        part = df[df[label_column] == class_value]
        ax.scatter(
            part["x"],
            part["y"],
            s=18,
            alpha=0.55,
            label=str(class_value)
        )

    query = payload["query_umap_2d"]
    ax.scatter(
        [query["x"]],
        [query["y"]],
        s=160,
        marker="*",
        label="query"
    )

    neighbors = pd.DataFrame(payload["neighbors_umap_2d"])

    ax.scatter(
        neighbors["x"],
        neighbors["y"],
        s=90,
        marker="o",
        label="top-k neighbors"
    )

    ax.set_title(f"{mode.capitalize()} UMAP Embedding Space")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    return fig

def search_images(image_path, lateral_image_path, mode, top_k):
    if image_path is None:
        return [], "Загрузите изображение.", None, None

    with open(image_path, "rb") as f:
        files = {
            "file": (os.path.basename(image_path), f, "image/png")
        }

        lateral_handle = None
        try:
            if mode == "teacher" and lateral_image_path is not None:
                lateral_handle = open(lateral_image_path, "rb")
                files["lateral_file"] = (
                    os.path.basename(lateral_image_path),
                    lateral_handle,
                    "image/png",
                )

            data = {
                "mode": mode,
                "top_k": int(top_k)
            }

            response = requests.post(
                f"{BACKEND_URL}/search",
                files=files,
                data=data
            )
        finally:
            if lateral_handle is not None:
                lateral_handle.close()

    if response.status_code != 200:
        return [], response.text, None, None

    payload = response.json()
    results = payload["results"]

    gallery_items = []
    text_lines = []

    text_lines.append(f"Режим поиска: {payload['mode']}")
    text_lines.append(f"Top-K: {payload['top_k']}")
    text_lines.append("")

    for item in results:
        image_file = item["image_path"]

        if payload["mode"] == "teacher":
            caption = (
                f"Top {item['rank']} | "
                f"{item.get('case_group', item['class_name'])} | "
                f"sim={item['similarity']:.3f}"
            )
        else:
            caption = (
                f"Top {item['rank']} | "
                f"{item['class_name']} | "
                f"sim={item['similarity']:.3f}"
            )

        gallery_items.append((image_file, caption))

        if payload["mode"] == "teacher":
            text_lines.append(
                f"Top {item['rank']}: uid={item['uid']}, "
                f"case={item.get('case_group', item['class_name'])}, "
                f"similarity={item['similarity']:.4f}, "
                f"Problems={short_text(item.get('Problems', ''))}, "
                f"Report={short_text(item.get('narrative_text', ''))}"
            )
        else:
            text_lines.append(
                f"Top {item['rank']}: uid={item['uid']}, "
                f"class={item['class_name']}, "
                f"similarity={item['similarity']:.4f}"
            )

    pca_fig = build_embedding_plot(payload)
    umap_fig = build_umap_plot(payload)

    return gallery_items, "\n".join(text_lines), pca_fig, umap_fig


def build_embedding_plot(payload):
    mode = payload["mode"]
    response = requests.get(f"{BACKEND_URL}{map_endpoint(mode, 'pca')}")
    points_payload = response.json()
    points = points_payload["points"]

    df = pd.DataFrame(points)
    label_column = "class_name" if "class_name" in df.columns else "class_id"

    fig, ax = plt.subplots(figsize=(7, 5))

    for class_value in sorted(df[label_column].unique()):
        part = df[df[label_column] == class_value]
        ax.scatter(
            part["x"],
            part["y"],
            s=18,
            alpha=0.55,
            label=str(class_value)
        )

    query = payload["query_2d"]
    ax.scatter(
        [query["x"]],
        [query["y"]],
        s=160,
        marker="*",
        label="query"
    )

    neighbors = pd.DataFrame(payload["neighbors_2d"])

    ax.scatter(
        neighbors["x"],
        neighbors["y"],
        s=90,
        marker="o",
        label="top-k neighbors"
    )

    ax.set_title(f"{mode.capitalize()} PCA Embedding Space")
    ax.set_xlabel("PCA-1")
    ax.set_ylabel("PCA-2")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    return fig


with gr.Blocks(title="MedImage Retrieval System") as demo:
    gr.Markdown(
        """
        # MedImage Retrieval System
        
        Веб-приложение для поиска похожих фронтальных рентгенографических снимков грудной клетки.
        
        Доступны режимы **Triplet Retrieval** и **Teacher-based Retrieval**.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                type="filepath",
                label="Загрузите frontal chest X-ray"
            )

            lateral_image = gr.Image(
                type="filepath",
                label="Опционально: lateral chest X-ray для teacher"
            )

            mode = gr.Radio(
                choices=["triplet", "teacher"],
                value="triplet",
                label="Режим поиска"
            )

            top_k = gr.Slider(
                minimum=1,
                maximum=10,
                value=5,
                step=1,
                label="Количество похожих изображений"
            )

            search_button = gr.Button("Найти похожие изображения")

        with gr.Column(scale=2):
            gallery = gr.Gallery(
                label="Top-K похожих изображений",
                columns=5,
                height=350
            )

            result_text = gr.Textbox(
                label="Информация о найденных случаях",
                lines=10
            )

    with gr.Tabs():
        with gr.Tab("PCA Visualization"):
            pca_plot = gr.Plot(label="PCA Embedding Space")

        with gr.Tab("UMAP Visualization"):
            umap_plot = gr.Plot(label="UMAP Embedding Space")

    search_button.click(
        fn=search_images,
        inputs=[input_image, lateral_image, mode, top_k],
        outputs=[gallery, result_text, pca_plot, umap_plot]
    )


print("Starting Gradio frontend...")

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )
