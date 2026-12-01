# Complainex AI: Customer Complaint Analysis & Response Assistant

A local educational prototype for analysing customer complaints with NLP and LLM techniques.

The app uses a local Ollama chat model for complaint classification and response drafting. It also retrieves information from fictional policy documents using BM25, dense vector search, or hybrid retrieval.

This repository contains the implemented prototype described in the coursework report. It is an educational demonstration and is not a production-ready customer-support system.

## Features

- Detects complaint category, sentiment, urgency, and summary.
- Generates a structured JSON response using persona, instructions, context, format, audience, tone, and data.
- Compares prompt-only, BM25, dense, and hybrid RAG approaches.
- Retrieves and displays relevant policy passages.
- Flags cases that may require human review.
- Includes a fictional evaluation set for workflow demonstration.
- Exports individual analyses and evaluation runs as JSON.
- Supports light and dark appearance modes.
- Shows deterministic human-review guardrails alongside model-generated review flags.
- Saves the latest successful assistant, comparison, and evaluation runs locally.
- Provides case-level optional 1–5 ratings for policy faithfulness, empathy, and clarity.

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- Ollama installed and running
- Enough RAM and storage for the selected local models

The workspace may contain a local `rag_env/` folder created from a Windows Python 3.12 environment. It is excluded from Git and should not be reused on another computer or committed. Create a new virtual environment using the instructions below.

## Installation

Open a terminal inside the project folder.

### Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Install the models

```text
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

The defaults in the app are:

- Chat model: `llama3.2:3b`
- Embedding model: `qwen3-embedding:0.6b`

Start Ollama if it is not already running:

```text
ollama serve
```

## How to run

Windows:

```powershell
python -m streamlit run app.py
```

macOS or Linux:

```bash
python -m streamlit run app.py
```

Open the local URL shown in the terminal, normally `http://localhost:8501`.

The app connects to `http://localhost:11434` by default. To use another Ollama host:

```powershell
$env:OLLAMA_HOST="http://your-ollama-host:11434"
python -m streamlit run app.py
```

macOS or Linux:

```bash
export OLLAMA_HOST="http://your-ollama-host:11434"
python -m streamlit run app.py
```

## How to use

1. Enter a fictional or anonymised complaint.
2. Select a retrieval method and the number of policy chunks in the sidebar.
3. Select **Analyse complaint**.
4. Review the category, sentiment, urgency, summary, suggested response, human-review flag, and policy evidence.
5. Use **RAG Comparison** to compare approaches on the same complaint. It defaults to prompt-only and hybrid. Select BM25 and dense as well to run all four. The chat model, embedding model, prompt template, and top-k setting are held constant for the approaches in a run. The retrieved context varies by approach. Retrieved policy sources, chunks, ranks, and passages appear together in a comparison table below the individual outputs. Long passages may be visually clipped in the table.
6. Use **Evaluation Lab** to run the built-in fictional cases and export the results as JSON.
7. Do not send a generated response to a customer until a human has reviewed it.

Use fictional or anonymised complaints only. Do not enter real personal, financial, password, or payment information.

The latest successful run from each section is saved locally in `.local_state/latest_runs.json` and restored when the app is reopened or refreshed. This file is excluded from Git, is not encrypted, and may contain complaints and generated responses. Do not enter sensitive information.

Chroma's persistent vector database is stored in `chroma_db/`. This repository currently includes persisted database files. It can contain multiple collections for different embedding models or policy-document versions, and collections are not automatically cleaned up. The database is not the same as the saved latest-run file.

The application does not load all embeddings into memory by itself for the initial setup: Chroma persists policy embeddings, and Ollama generates embeddings for policy chunks or queries when required.

## Project structure

- `app.py` - Streamlit application and all implemented workflows.
- `policies/` - Fictional policy documents used for BM25, dense and hybrid retrieval.
- `chroma_db/` - Persistent local Chroma vector database. It may be recreated when model or policy settings change.
- `Screenshots/` - Interface and evaluation screenshots referenced below.
- `requirements.txt` - Python package dependencies.
- `.streamlit/config.toml` - Streamlit theme configuration.
- `.gitignore` - Excludes local environments and saved run data.
- `.local_state/latest_runs.json` - Unencrypted local saved state, created at runtime and excluded by Git.

Policy sources are read only from the `.md` files in `policies/`; the application does not provide a policy-document upload interface.

| Policy file | Coverage |
|---|---|
| `billing_and_privacy.md` | Duplicate or incorrect charges, payment security, account compromise and privacy incidents |
| `delivery_and_damaged_goods.md` | Delivery delays, marked-delivered parcels, damaged products and human review |
| `returns_and_refunds.md` | Standard returns, refund approval, exceptions and customer returns |

## Application screenshots

The screenshots below show the complaint assistant, retrieval comparison, and evaluation workflow. The evaluation values shown are one illustrative run, not a validated benchmark.

<details>
<summary>Complaint Assistant</summary>

![Complaint assistant interface](Screenshots/1.1%20-%20Complaint%20Assistant%20Interface.png)

![Complaint analysis result](Screenshots/1.2%20-%20Complaint%20Analysis%20Result.png)

![Retrieved policy evidence](Screenshots/1.3%20-%20Complaint%20Analysis%20Evidence.png)

</details>

<details>
<summary>RAG Comparison</summary>

![RAG comparison interface](Screenshots/2.1%20-%20RAG%20Comparison%20Interface.png)

![Prompt-only and hybrid comparison results](Screenshots/2.2%20-%20RAG%20Comparison%20Result.png)

![BM25 and dense comparison results](Screenshots/2.3%20-%20RAG%20Comparison%20Result.png)

![Retrieved policy comparison table](Screenshots/2.4%20-%20RAG%20Policy%20Comparison.png)

</details>

<details>
<summary>Evaluation Lab</summary>

![Fictional labelled evaluation cases](Screenshots/3.1%20-%20Labelled%20Evaluation%20Set.png)

![Evaluation metrics and confusion matrix](Screenshots/3.2%20-%20Evaluation%20Metrics.png)

![Case-level evaluation and human rating controls](Screenshots/3.3%20-%20Case%20Evaluation%20and%20Human%20Rating.png)

</details>

## Limitations

- This is a coursework prototype, not a production system.
- The policy documents and evaluation labels are fictional.
- The app does not train or fine-tune the language model.
- Retrieved passages can be incomplete or irrelevant.
- Generated answers can contain mistakes or unsupported statements.
- The built-in evaluation is too small to establish real-world accuracy.
- Local execution does not guarantee data privacy or security.
- Results may be affected by model, prompt, chunking, retrieval, and top-k settings.
- A human reviewer must approve every customer-facing response.
- The Evaluation Lab is a small illustrative task evaluation, not an automated software test suite.

The evaluation lab calculates source-level Precision@k, Recall@k, MRR, classification metrics, and a category confusion matrix using its fictional labels. Source-level retrieval metrics count each policy file once, rather than scoring every retrieved chunk separately. Human-review precision and recall are measured after the app's deterministic review guardrails have been applied, so they do not represent the model's unmodified predictions. These values are illustrative, not a validated benchmark. The app does not calculate ROUGE, BERTScore, memory use, or repeated-run consistency.

Optional human-assessment ratings in the Evaluation Lab are included in an evaluation JSON export, but are not restored from the saved latest run after a refresh.


## Illustrative evaluation results

An initial run of the 32 fictional labelled cases produced the following illustrative results:

| Measure | Result |
|---|---:|
| Category accuracy | 56% |
| Macro-precision | 0.65 |
| Macro-recall | 0.55 |
| Macro-F1 | 0.53 |
| Sentiment accuracy | 75% |
| Urgency accuracy | 69% |
| Human-review precision (after guardrails) | 86% |
| Human-review recall (after guardrails) | 60% |
| Source Precision@k | 0.45 |
| Source Recall@k | 0.92 |
| MRR | 0.92 |

These values describe one small fictional run and must not be interpreted as a validated benchmark or evidence that hybrid retrieval outperforms the other approaches. The screenshots show example outputs only.

Fine-tuning, LoRA, QLoRA, a larger independently reviewed dataset, multilingual testing, ROUGE, BERTScore, repeated-run consistency and memory/performance testing are not implemented by this repository.

## Troubleshooting

- **Cannot connect to Ollama:** start Ollama and verify `http://localhost:11434` is available.
- **Model not found:** run `ollama list`, then use `ollama pull MODEL_NAME` for the missing model.
- **Wrong interpreter:** activate the project virtual environment and install dependencies with `python -m pip install -r requirements.txt`.
- **Package conflict:** use the separate `.venv` environment rather than the base Python or Anaconda environment.
- **Embedding model error:** check the embedding model name in the sidebar and run `ollama pull qwen3-embedding:0.6b` if it is missing.
- **Chroma indexing is slow:** first-run indexing may take time. Later runs reuse the persistent collection.


## Coursework topics

The app demonstrates the following coursework topics:

- **Lesson 1:** NLP classification, summarisation, text preprocessing, and text hierarchy.
- **Lesson 2:** Transformer and neural-network concepts used by pre-trained language models.
- **Lesson 3:** The app uses a pre-trained local language model for autoregressive text generation. Pre-training is not implemented.
- **Lesson 4:** The app demonstrates prompt engineering and structured output. Fine-tuning, SFT, PEFT, LoRA, and QLoRA are not implemented.
- **Lesson 5:** RAG, chunking, embeddings, vector databases, sparse/dense/hybrid retrieval, and generation.

The latest successful run from each app section is saved locally, and evaluation runs can also be exported as JSON. Claims about accuracy, legal compliance or production suitability must be supported by appropriate evidence.