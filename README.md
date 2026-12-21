# Document Intelligence Lab
## Intelligent Document Classification and Semantic Search Using NLP and Transformer Embeddings
**Abdul Hadi | BS Computer Science | Data Science & AI portfolio**

[Open the interactive GitHub Pages dashboard](https://abdulhadi-bscs.github.io/nlp-document-intelligence/)

This reproducible educational NLP study compares classical sparse text features, latent semantic analysis and pretrained MiniLM transformer embeddings, for four-topic classification and document retrieval. The dashboard implements local TF-IDF and LSA inference and an optional on-demand MiniLM model (network required, no API key).

### Measured benchmark
Stratified samples from the official AG News training and test files (2,400 training, 600 held-out; seed 42). Models use the same logistic regression family. TF-IDF vocabulary, SVD and classifiers are fitted only on the training set. MiniLM is pretrained, not fine-tuned.

| Classification model | Test accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + logistic regression | 85.50% | 85.55% |
| LSA + logistic regression | 81.33% | 81.47% |
| MiniLM + logistic regression | 87.83% | 87.81% |

| Retrieval | Precision@5 (topic proxy) | Hit@5 | MRR@5 |
|---|---:|---:|---:|
| TF-IDF | 41.83% | 88.33% | 0.649 |
| LSA | 48.43% | 90.17% | 0.663 |
| MiniLM | 67.47% | 95.17% | 0.807 |

The retrieval index comprises 200 training headlines, 50 per class. Each held-out title+description is a query. A match means the predicted document's known topic equals the query's known topic, not a human assessment of relevance. These point estimates do not establish statistical superiority or generalization beyond this benchmark.

### Dashboard features
- Classify free text, choose representation and view four model scores.
- Natural language search over indexed headlines with cosine similarity and ranked results.
- Switch classification confusion matrices and per-class precision, recall and F1.
- Compare the three representation approaches and download the evaluation JSON.
- Responsive static HTML; no backend or API key. Offline TF-IDF and LSA; optional browser transformer requires CDN and Hugging Face availability. Browser transformer runtime can differ slightly from Python.

### Reproduce
[Download the complete reproducible source archive](Abdul_Hadi_NLP_Project_Source.zip) if using the GitHub web release. Python 3.12 recommended.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python research.py
python build_dashboard.py
python -m unittest discover -s tests -v
```

Open index.html. For optional browser transformer inference, serve the folder (python -m http.server 8000) and visit localhost:8000. The data and ONNX model downloads are cached locally and not committed. No complete original article text or source model weights is redistributed in this repository. The dashboard includes a limited headline-only index plus model parameters.

### Provenance and responsible reuse
- Zhang, Zhao & LeCun (2015), *Character-level Convolutional Networks for Text Classification*, AG News benchmark, https://arxiv.org/abs/1509.01626. CSV mirror: https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv. Underlying news articles may be copyrighted; consult source terms before reuse or redistribution.
- Sentence Transformers all-MiniLM-L6-v2, model card https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 ; quantized ONNX port https://huggingface.co/Xenova/all-MiniLM-L6-v2.
- Data and model SHA-256 checksums recorded in benchmark.json.
- English-language historical benchmark, four categories, fixed sample. No human relevance annotations or out-of-domain test, no calibration or significance claim.

### Student contribution
This initial implementation is AI-assisted educational scaffolding prepared for Abdul Hadi. Independent student contributions are not yet recorded. Reproduce the benchmark, inspect model errors, build a human-labeled query set, and commit original improvements before claiming individual authorship or research experience. See STUDENT_GUIDE.md.
