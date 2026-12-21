# Student contribution and interview guide
1. Run the benchmark from a fresh virtual environment. Record Python and library versions and verify hashes.
2. Explain TF-IDF, cosine similarity, truncated SVD, WordPiece tokenization, attention masks, mean pooling and normalization. Why is MiniLM pretrained rather than fine-tuned?
3. Analyze at least 20 misclassifications per model, without tuning on the final test set. Record recurring error patterns and propose a separate validation split.
4. Create 20 original information-seeking queries; manually label relevant headlines using a clear rubric. Compare Precision@5, MRR and nDCG using genuine relevance labels.
5. Commit your own changes, including a short experiment log, code and results. Report actual contributions and AI assistance transparently.
6. Explain the difference between topic-label agreement and true relevance; why a four-topic historical news benchmark does not establish generalization to academic papers, documents, or multilingual content.
