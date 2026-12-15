# RAG RGPD

A question-answering assistant on French data protection rules that runs entirely on your machine. It searches the GDPR, 10 CNIL practical guides and 4 CNIL sanction decisions, answers in French and cites the passages it used.

![Demo at 4x speed](assets/demo.gif)

Full-speed recording: [assets/demo.mp4](assets/demo.mp4)

## Run it

```bash
git clone https://github.com/YanisMtcr/GdprRagAssistant.git
cd GdprRagAssistant
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Build the vector store by running `notebooks/01_ingestion.ipynb`. It reads the PDFs in `data/raw/` and writes the ChromaDB collections to `data/chroma_db/`.
2. Start the app with `python app.py`, then open http://localhost:7860.

The first run downloads the models from Hugging Face. Generation runs on a CUDA GPU, on Apple Silicon (MPS) or on the CPU.

## How it works

- Ingestion: each type of source is split its own way. The GDPR is cut article by article, CNIL guides with a recursive text splitter, and sanction decisions on their numbered sections. Every chunk keeps its source and title.
- Retrieval: `intfloat/multilingual-e5-base` embeddings stored in ChromaDB. The app returns the 4 closest chunks by default and can filter by source type (GDPR, CNIL guide or sanction).
- Generation: `Qwen/Qwen2.5-3B-Instruct` with a prompt that requires a citation such as `[source: RGPD Article 99]` after each claim.
- Interface: a Gradio chat that shows the answer, the sources used and the retrieval and generation times.

## Evaluation

The test set has 20 questions, each with the documents that should be retrieved, keywords the answer should contain and a reference answer (`evaluation/qa_dataset.json`).

- recall@4: share of questions where at least one expected document is among the 4 retrieved chunks.
- Keyword score: average share of the expected keywords found in the answer. It is strict: a correct answer phrased differently scores low.

The configuration was chosen in three steps in `notebooks/02_experiments.ipynb`: embedders with Qwen2.5-1.5B and the strict prompt, then LLMs with the embedder that had the best recall@4, then prompts with the best LLM.

### Embedders

| Embedder | recall@4 | Keyword score |
|---|---|---|
| all-MiniLM-L6-v2 | 0.667 | 0.126 |
| multilingual-e5-base | 0.611 | 0.191 |
| Solon-embeddings-base-0.1 | 0.611 | 0.191 |

### LLMs

| Model | Keyword score | Median generation time |
|---|---|---|
| TinyLlama-1.1B-Chat | 0.062 | 22.0 s |
| Qwen2.5-1.5B-Instruct | 0.106 | 2.3 s |
| Qwen2.5-3B-Instruct | 0.183 | 3.9 s |

### Prompts

| Prompt | Keyword score |
|---|---|
| Strict: answer only from the context, otherwise "Je ne sais pas" | 0.183 |
| Citation: a source after each claim | 0.247 |
| Structured: answer, legal basis, example | 0.192 |

The app keeps Qwen2.5-3B and the citation prompt. It uses multilingual-e5-base instead of MiniLM because e5 scored higher on answer keywords (0.191 against 0.126).

## Project layout

```
src/ingestion.py      PDF parsing and chunking for each source type
src/embedding.py      embedding model wrapper
src/vectorstore.py    ChromaDB collection and filtered queries
src/generation.py     local LLM on CUDA, MPS or CPU
src/prompts.py        the three prompt templates
src/rag_pipeline.py   retrieval then generation, with timings
app.py                Gradio interface
notebooks/            01 ingestion, 02 experiments, 03 demo, 04 quick LLM comparison
evaluation/           question set, metrics and results
data/raw/             source PDFs, listed in data/raw/README.md
```

## Sources

All documents are public: the GDPR text from the Official Journal of the European Union, and the guides and sanction decisions from cnil.fr. The full list is in [data/raw/README.md](data/raw/README.md).

## License

Apache 2.0
