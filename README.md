# Complainex AI : Customer Complaint Analysis & Response Assistant

A local educational prototype for analysing customer complaints and demonstrating NLP and LLM techniques.

## What is included

- Complaint category, sentiment, urgency, and summary analysis using a local Ollama chat model.
- Structured response generation (JSON) using a prompt with persona, instructions, context, format, audience, tone, and data.
- Policy ingestion with paragraph-first chunking and a recursive character fallback.
- Chroma persistent vector database for dense semantic retrieval.
- BM25 sparse retrieval and hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Prompt-only baseline for comparison with RAG approaches.
- Side-by-side prompt-only, BM25, dense, and hybrid comparison on the same complaint.
- A small fictional labelled evaluation set reporting category precision/recall/macro-F1, sentiment and urgency accuracy, and human-review precision/recall.
- Optional human ratings for policy faithfulness, empathy, and clarity, included in the evaluation JSON export.
- Retrieved policy evidence displayed beside the generated response.
- Light and dark appearance modes switchable from the sidebar.
- Human-review flags for fraud, privacy/security issues, legal threats, safety concerns, disputed payments, ambiguous facts, and unsupported policy requests.
- Policy-based escalation guardrails that force human review when retrieved instructions or high-risk complaint types require it.
- JSON export for recording individual test runs.

## Important scope and limitations

This is a coursework prototype, not a production system. The policy files are fictional examples. Real customer personal, financial, or sensitive information must not be entered. Human approval is required before any response is sent.

The app does not train or fine-tune the LLM. It uses a pre-trained model. Fine-tuning, SFT, PEFT, LoRA, and QLoRA should be critically discussed in the report as alternative approaches. Implementation is not required to demonstrate the selected prompt + RAG approach. The built-in labels and scores are an illustrative software demonstration, not validated evidence or a representative evaluation. Performance claims require a sufficiently large, independently labelled test set.

## Coursework use case and approach

The selected domain is customer service, specifically complaint triage and response drafting. The assistant classifies complaint category and sentiment, summarises the issue, retrieves relevant policy passages, drafts a suggested response, and flags cases for human review. It is intended to support customer service employees, not replace human decisions.

The selected approach is prompt engineering with hybrid Retrieval-Augmented Generation (RAG) using a pre-trained local chat model. Policy documents can be updated independently of model training. Retrieval can still miss relevant information or return irrelevant passages, and generated responses can still be wrong. Human approval remains necessary.

### Approaches for critical comparison

- **Prompt-only:** provides a simple baseline without external policy retrieval. It may rely on model knowledge and produce unsupported company-specific claims.
- **Prompt + RAG:** supplies retrieved policy text to the model. It supports policy updates without retraining, but depends on document quality, chunking, embeddings, retrieval, and correct use of context.
- **Full fine-tuning:** updates all model weights using task-specific training data. It requires suitable data, compute, and evaluation. It is not implemented in this prototype.
- **Supervised fine-tuning (SFT):** trains with labelled instruction and response examples. SFT can use full fine-tuning or a parameter-efficient method.
- **Parameter-efficient fine-tuning (PEFT):** updates a smaller set of model parameters. LoRA uses low-rank adapters, while QLoRA combines LoRA with quantization. These methods still require suitable labelled data, compatible model weights, compute, and evaluation. They are alternatives for report analysis, not features performed by this app.

## Requirements

- Windows / macOS / Linux
- Python 3.10 or newer (Python 3.11 recommended)
- Ollama installed and running
- Enough RAM/storage for the chosen local models

## Project structure

- `app.py` - Streamlit application and local Ollama integration.
- `requirements.txt` - Python dependencies.
- `policies/` - Fictional policy documents used for retrieval.
- `chroma_db/` - Persistent local Chroma vector database.
- `rag_env/` - Existing Windows virtual environment, when included in the local copy.
- `README.md` - Setup, usage, evaluation, and report guidance.

## Windows installation (recommended: separate virtual environment)

Extract the ZIP. Open PowerShell inside the project folder (`Complainex AI`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pull the chat and embedding models:

```powershell
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

If Ollama is already running in the background, leave it running. Otherwise, start it in a separate PowerShell window:

```powershell
ollama serve
```

By default, the app connects to `http://localhost:11434`. To use another Ollama host, set `OLLAMA_HOST` before starting Streamlit:

```powershell
$env:OLLAMA_HOST="http://localhost:11434"
python -m streamlit run app.py
```

Start the application:

```powershell
python -m streamlit run app.py
```

Open the local URL shown in the terminal, normally `http://localhost:8501`.

## macOS / Linux installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
ollama serve
python -m streamlit run app.py
```

On macOS or Linux, run `ollama serve` in a separate terminal if Ollama is not already running.

## Using the existing Windows environment

If this project copy already contains `rag_env`, PowerShell can activate it with:

```powershell
.\rag_env\Scripts\Activate.ps1
python -m streamlit run app.py
```

The separate `.venv` setup above remains preferable for a fresh installation because it installs dependencies from `requirements.txt`.

## Installation check

Before starting the app, confirm that Ollama is reachable and both models are available:

```text
ollama list
curl http://localhost:11434/api/tags
```

The chat model should appear in `ollama list`; the two model names must match the values entered in the Streamlit sidebar.

## First use

1. The default chat model is `llama3.2:3b`. The default embedding model is `qwen3-embedding:0.6b`.
2. Select `Hybrid (BM25 + dense)` for the main RAG demonstration.
3. Enter a fictional complaint and select **Analyse complaint**.
4. Review the category, sentiment, summary, suggested response, escalation flag, and retrieved policy chunks.
5. In **Approach comparison**, run prompt-only and RAG approaches against the same complaint. Compare the outputs without assuming RAG is always better.
6. In **Evaluation lab**, select fictional cases, review reference labels and model outputs, optionally provide human ratings, and export the run as JSON.
7. Review the coursework analysis, ethical considerations, and report checklist in this README.

## Proposed coursework evaluation

A larger, independently labelled dataset should represent complaint categories such as delivery, refund, damaged product, billing, account or privacy, and other. The report proposes approximately 300 fictional, anonymised, or appropriately authorised examples. Each example can include expected sentiment, category, main issue, urgency or escalation status, relevant policy passages, and key facts required in a correct response. Human reviewers should check labels. Development and test examples should remain separate, and test examples should not be repeatedly used to tune prompts.

The same complaints should be tested under each configuration:

- **Experiment A:** No RAG (prompt-only).
- **Experiment B:** BM25 sparse retrieval.
- **Experiment C:** Dense semantic retrieval.
- **Experiment D:** Hybrid BM25 + dense retrieval.

The evaluation lab currently reports category accuracy, macro-precision, macro-recall, macro-F1, sentiment and urgency accuracy, and human-review precision and recall. It also supports optional human ratings for response quality. Its built-in cases are fictional demonstrations only.

A fuller evaluation should report classification accuracy, precision, recall, macro-F1, and a confusion matrix. Retrieval should be assessed with Precision@k, Recall@k, and optionally Mean Reciprocal Rank (MRR), using manually labelled relevant policy passages. Generated summaries and responses can be compared with ROUGE or BERTScore and reviewed by people for factual correctness, policy faithfulness, relevance, clarity, empathy, completeness, and actionability. Automatic text similarity cannot establish factual or policy correctness.

Safety testing should include ambiguous complaints, missing information, privacy or security issues, and cases where policy evidence is insufficient. Report escalation misses, unsupported promises, sensitive-data requests, response latency, failures, and approximate resource use. Keep the model, prompt, policy version, embedding model, and top-k setting fixed where possible. Record the model version, retrieval method, complaint identifier, retrieved passages, output, and human ratings.

The current app does not calculate retrieval ranking metrics, ROUGE, BERTScore, memory use, or repeated-run consistency. Those remain proposed measures for a larger study. Illustrative outputs and scores are not evidence of real-world performance.

## Ethical considerations for the report

- **Hallucinations and reliability:** an unsupported refund condition or replacement promise could harm customers. Retrieved policy evidence, constrained prompts, validated output, and human approval reduce risk but do not eliminate errors.
- **Privacy and data protection:** complaints can contain personal or financial information. The policies are fictional and real sensitive data must not be entered. Local model execution does not guarantee privacy or security. A real deployment would require data minimisation, access controls, retention and deletion rules, and appropriate security review.
- **Bias and language limitations:** classification may vary across dialects, writing styles, and languages. The prototype has not been validated for Sinhala, Tamil, or Singlish. Separate evaluation on representative, ethically sourced examples is required.
- **Security and accountability:** customer messages are treated as untrusted input and human review is retained, but prompt-injection and output-validation safeguards are not guarantees. Customer service staff remain responsible for reviewing drafts and making decisions.

The report should verify and cite any applicable Sri Lankan data-protection law and amendments using authoritative sources. This prototype does not establish legal compliance.

## Critical reflection notes

The prototype uses fictional policies and eight built-in fictional evaluation cases. These demonstrate the workflow but do not establish accuracy or suitability for real customer service. A live damaged-product test initially failed to flag human review based on the model output. A rule-based escalation guardrail was added, but it cannot guarantee that every risky case will be detected.

Stronger evidence requires a larger independently labelled dataset, reviewer agreement, repeated tests, subgroup and adversarial evaluation, and measured latency and resource use. More complete and versioned policy documents may improve retrieval. The local model may still misunderstand complex or multilingual complaints. The app does not train a model or replace human judgement.


## Built-in fictional test complaints

- My parcel arrived yesterday, but the glass bottle was broken. I would like a replacement.
- I was charged twice for the same order. Please investigate.
- My order is marked as delivered, but I have not received it.
- I want a refund, but I bought the item three weeks ago.
- I think someone accessed my account and used my payment details.

## Screenshots for the appendix

1. Application home page and model/retrieval settings.
2. Complaint classification and summary.
3. Retrieved policy chunks with their source names.
4. Suggested response and policy basis.
5. A high-risk complaint showing human-review escalation.
6. Same complaint under prompt-only and RAG settings for comparison.

## Troubleshooting

- `Cannot connect to Ollama`: start Ollama and check `http://localhost:11434` is available.
- Model not found: run `ollama list`, then `ollama pull MODEL_NAME`.
- Embedding model error: verify `qwen3-embedding:0.6b` is installed, or change the embedding model name in the sidebar to an installed Ollama embedding model.
- `ModuleNotFoundError` for a project dependency (such as `rank_bm25`): activate the project's virtual environment, run `python -m pip install -r requirements.txt`, then start the app with `python -m streamlit run app.py`. Using `python -m` for both commands ensures installation and launch use the same interpreter.
- Python package conflicts: use the separate `.venv` shown above. Do not install this app's dependencies into the base Anaconda environment used by other coursework.
- Chroma first-run indexing can take a little time. Subsequent runs reuse the persistent collection for the same policy files and embedding model.

## How it maps to Lessons 1–5

- **Lesson 1:** NLP tasks, text classification, text hierarchy, tokenisation and text preprocessing concepts.
- **Lesson 2:** neural networks and Transformer self-attention concepts provide the model background. This app uses a pre-trained model. It does not implement attention layers itself.
- **Lesson 3:** pre-training, autoregressive generation, and the distinction between a pre-trained model and downstream application.
- **Lesson 4:** prompt engineering, in-context instruction, structured output, and comparison with fine-tuning / PEFT / LoRA / QLoRA.
- **Lesson 5:** RAG ingestion, chunking, embeddings, vector database, sparse/dense/hybrid retrieval, augmentation, generation, and advanced RAG ideas.

## Report honesty

The application should be described as a prototype, and reports should include only experiments that were performed. Evaluation results are held in the current Streamlit session unless exported. Claims that the application is production-ready, legally compliant, hallucination-free, or has a particular accuracy require supporting evidence. The prototype supports the coursework. It does not replace the required 2,500–3,000-word critical analytical report or its minimum eight Harvard-style references.
