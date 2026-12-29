# Gemini shoe recommendations

Find up to three shoes from ShoesStore.pdf using personal preferences such as
activity, audience, color and budget. The CLI and Streamlit app share main.py.

## Run locally

Tested on Windows with Python 3.13. From the repository root in PowerShell run

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a local .env file with GEMINI_API_KEY=your_key. Optional overrides are
GEMINI_MODEL (default gemini-3.6-flash) and GEMINI_EMBEDDING_MODEL
(default gemini-embedding-001). Keep .env private.

```powershell
python -m streamlit run app.py
python main.py "Adidas running shoes under $200"
python -m unittest -v
```

The first search sends catalog text to Gemini for embedding. Each search sends
preferences and retrieved product information to Gemini and uses API quota.
Uploaded photos stay local. Tests use synthetic embeddings and require no API key.

## Pipeline

1. PyPDF2 reads one product per page, using the first nonempty line as its name.
   LangChain splits each page separately at up to 800 characters with up to
   100 characters of overlap. Scanned pages without text are skipped.
2. Gemini embeds each chunk. NumPy normalizes vectors for cosine search.
   ChromaDB persists vectors, text and page numbers in .chroma. Changing
   catalog chunks or the embedding model creates a new collection.
3. The query embedding retrieves up to 16 chunks. The pipeline takes up to
   eight distinct products and recovers the full pages for context. Optional
   local MediaPipe photo matching adds the five closest visual candidates.
4. A LangChain prompt asks Gemini to rank matches and explain the fit.
   A Pydantic schema defines the output. Python discards duplicate and unknown
   page numbers and supplies product names and facts directly from the PDF.
   The CLI prints JSON and returns an empty list for no matches.

Personalization uses the current request. Gemini evaluates preference and
budget fit, so check the source page before relying on a recommendation.
PDF extraction can merge words. Retail prices do not establish current
pricing, stock or size availability.

The notebook is exploratory and is not required to run the application.
