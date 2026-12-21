# Gemini Shoe Store Assistant

A small retrieval-augmented generation (RAG) demo that uses the shoe catalog in
`ShoesStore.pdf` to answer product questions. The repository has two Python
entry points: a command-line-style script (`main.py`) and a Streamlit interface
(`app.py`).

## How it works

### `main.py` — text-based recommendations

1. Reads `ShoesStore.pdf` from the repository directory and extracts text page
   by page.
2. Splits each page's text into chunks of up to 1,000 characters, with a
   one-character overlap.
3. Creates Google Gemini text embeddings for the chunks and adds catalog
   documents and embeddings to an in-memory ChromaDB collection using cosine
   distance.
4. Embeds a built-in sample request, retrieves the two closest catalog results,
   and passes those results and the request to a Gemini chat model.
5. Prints the generated shoe recommendation.

The sample request is currently defined in the source code; this script does
not yet accept a question from the command line.

### `app.py` — Streamlit interface

The app displays a customer-service page with a text box and an image upload
control. It extracts catalog text and images from `ShoesStore.pdf`, creates
image embeddings with the included MediaPipe model
(`mobilenet_v3_small_075_224_embedder.tflite`), and stores them with catalog
text in an in-memory ChromaDB collection. When **Get Answer** is clicked, the
uploaded image is used to retrieve up to five catalog entries; the question and
retrieved entries are then passed to Gemini to generate a response.

Both a question and an image are currently required to get an answer. The
retrieval step uses the image, while the question guides the generated response.

## Setup

Use Python with `pip`. The repository does not currently include a
`requirements.txt` or pinned dependency versions.

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. Install the packages used by the scripts:

   ```powershell
   python -m pip install python-dotenv PyPDF2 requests numpy ipywidgets google-genai langchain-google-genai langchain-core langchain-text-splitters chromadb streamlit opencv-python pdfplumber matplotlib Pillow mediapipe
   ```

3. Set the Gemini API key in a `.env` file in the repository root:

   ```dotenv
   GEMINI_API_KEY=your_gemini_api_key
   ```

   The scripts load this file with `python-dotenv`. `.env` is ignored by Git;
   do not commit API keys.

4. Keep `ShoesStore.pdf` in the repository root. The Streamlit app also needs
   `mobilenet_v3_small_075_224_embedder.tflite` there.

## Run

Run the text-based demo:

```powershell
python main.py
```

Run the Streamlit app:

```powershell
streamlit run app.py
```

Both entry points call external Gemini services and require a valid API key and
network access. They create an in-memory ChromaDB collection while running, so
catalog embeddings are rebuilt on each run and are not persisted between runs.

## Current limitations

- The scripts process the catalog and build embeddings at startup, which can
  take time and incur Gemini API usage in `main.py`.
- `main.py` assigns IDs for 20 catalog entries; the PDF must match the
  assumptions in the script for ingestion to succeed.
- The app uses the uploaded image for retrieval; it does not currently use
  text-based search to retrieve catalog entries.
- Dependencies are not version-pinned, and no automated test suite is included.

## Repository contents

- `main.py` — text-based Gemini/ChromaDB recommendation demo.
- `app.py` — Streamlit customer-service interface with image retrieval.
- `ShoesStore.pdf` — shoe catalog used by both entry points.
- `mobilenet_v3_small_075_224_embedder.tflite` — MediaPipe image embedding
  model used by the Streamlit app.
- `api-setup.ipynb` — notebook for experimenting with the Google Generative AI
  API.
