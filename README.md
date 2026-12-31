# YouTube Transcript RAG with LangChain and Gemini

Ask questions about a YouTube video and get answers grounded in its transcript. This notebook builds a Retrieval-Augmented Generation (RAG) pipeline step by step, then combines the pieces into a single LangChain Expression Language (LCEL) chain.

## How it works

```mermaid
flowchart LR
    A[YouTube transcript] --> B[Split into chunks]
    B --> C[Gemini embeddings]
    C --> D[(FAISS index)]
    Q[Question] --> E[Retriever]
    D --> E
    E --> F[Prompt with context]
    Q --> F
    F --> G[Gemini]
    G --> H[Answer]
```

| Stage | Implementation |
|---|---|
| Transcript | `youtube-transcript-api` (English captions) |
| Splitting | `RecursiveCharacterTextSplitter`, 1000 characters with 200 overlap |
| Embeddings | `models/gemini-embedding-001` |
| Vector store | FAISS (in memory) |
| Retrieval | Similarity search, top 4 chunks |
| Generation | `gemini-3.5-flash-lite`, up to 300 output tokens |

## Getting started

### Prerequisites

- Python 3 (developed on 3.13.5)
- Jupyter Notebook, JupyterLab, VS Code or Google Colab
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### Installation

```bash
pip install -U youtube-transcript-api langchain-core langchain-community \
  langchain-google-genai langchain-text-splitters faiss-cpu
```

### Run

1. Open `main.ipynb`.
2. Run the cells from top to bottom.
3. Enter your Gemini API key when prompted. If `GOOGLE_API_KEY` is already set, there's no prompt.

## Usage

To use a different video, change the ID (the part after `v=` in the URL):

```python
video_id = "ry9SYnV3svc"
```

Then re-run the cells below it and ask your question:

```python
print(main_chain.invoke("What are the main ideas explained in this video?"))
```

## Example

The default video is a short English conversation about a new job and daily routines.

**Question:** Is the topic of nuclear fusion discussed in this video? If yes, what was discussed?

**Answer:** I do not know.

The prompt tells the model to answer only from the transcript, so it declines when the context doesn't cover the question.

## Limitations

- The video needs English captions.
- YouTube may block transcript requests, particularly from cloud-hosted environments.
- The index isn't saved to disk, so it's rebuilt on each run.
- Only the top 4 chunks reach the model. For longer videos, a "summarize the video" question won't cover the whole transcript.
- `langchain-community`, which provides the FAISS wrapper here, is being sunset.

## Possible improvements

- Save and reload the FAISS index
- Include timestamps in answers
- Add map-reduce summarization for long videos
- Build a simple web interface
