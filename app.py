import numpy as np
import streamlit as st

from main import PDF, ROOT, recommend


def photo_ranking(upload):
    import mediapipe as mp
    import pdfplumber
    from PIL import Image
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    model = ROOT / "mobilenet_v3_small_075_224_embedder.tflite"
    options = vision.ImageEmbedderOptions(
        base_options=python.BaseOptions(model_asset_path=str(model)), l2_normalize=True
    )
    with vision.ImageEmbedder.create_from_options(options) as engine:
        def embed(image):
            rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(image.convert("RGB")))
            return engine.embed(rgb).embeddings[0].embedding

        query = embed(Image.open(upload))
        scores = {}
        with pdfplumber.open(PDF) as pdf:
            for number, page in enumerate(pdf.pages, 1):
                if page.images:
                    img = max(page.images, key=lambda i: i["width"] * i["height"])
                    bounds = (img["x0"], img["top"], img["x1"], img["bottom"])
                    crop = page.crop(bounds, strict=False).to_image().original
                    scores[number] = np.dot(query, embed(crop))
    return sorted(scores, key=scores.get, reverse=True)


st.title("Find your next pair")
st.caption("Search the shoe catalog by activity, fit, budget and style.")
with st.form("search"):
    request = st.text_area("What are you looking for?",
                           placeholder="Black running shoes under $200 with cushioning")
    photo = st.file_uploader("Reference photo (optional, processed locally)", type=["jpg", "jpeg", "png"])
    submitted = st.form_submit_button("Find shoes", type="primary")

if submitted:
    if not request.strip():
        st.warning("Describe the shoes you want first.")
        st.stop()
    with st.spinner("Searching the catalog..."):
        try:
            ranking = photo_ranking(photo) if photo else None
        except Exception:
            st.warning("Could not compare the photo. Searching by text only.")
            ranking = None
        try:
            results = recommend(request, ranking)
        except Exception as error:
            st.error(f"Search failed ({type(error).__name__}). Check the catalog, Gemini key, models and quota.")
            st.stop()
    if not results:
        st.info("No matching shoes found. Try a different style or budget.")
    for item in results:
        with st.container(border=True):
            st.subheader(item["name"])
            st.text(item["reason"])
            with st.expander(f"Catalog details - page {item['page']}"):
                st.text(item["facts"])
