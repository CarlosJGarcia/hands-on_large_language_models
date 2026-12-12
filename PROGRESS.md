# Learning Progress Tracker

| Chapter | Completion Status | Date Completed | Notes |
|---------|------------------|----------------|-------|
| *Section 1 - Understanding Language Models* |
| 1. Introduction | Completed | 03/Apr/2026 | - |
| 2. Tokenization and embeddings | Completed | 12/Apr/2026 | - |
| 3. Looking into LLMs | Completed | 13/Apr/2026 | - |
| *Section 2 - Using Pretrained Language Models* |
| 4. Text classification | Completed | 19/Apr/2026 | - |
| 5. Text clustering and topic modeling | Started | - | Library issues |
| 6. Prompt engineering | Completed | 24/Apr/2026 | - |
| 7. Advanced text generation techniques and tools | Ongoing | - | - |
| 8. Semantic Search and Retrieval - Augmented Generation| Completed | 17/May/2026 | - |
| 9. Multimodal Large Language Models | Ongoing | - | - |
| *Section 3 - Training and Fine-Tuning Language Models* |
| 10. Creating Text Embedding Models | Completed | 27/Apr/2026 | - |
| 11. Fine-Tuning Representation Models for Classification | Not started | | - |
| 12. Fine-Tuning Generation Models | Completed | 28/Apr/2026 | - |


### Libraries

- Data Science:
    - numpy, scipy, pandas

- Visualization:
    - matplotlib: estático
    - plotly    : interactivo

- Traditional Machine Learning:
    - sci-kit-learn: random forests, no GPU

- Deep Learning:
    - keras, tensorflow: Google
    - pytorch          : Meta (Facebook)

- Large Language Models:
    - Core
        - transformers: Models in Hugging Face
        - accelerate  : Bridge  CPU -> GPU, from HF
        - bitsandbytes: Quantization. Called by Transformers when we load a model with parameter load_in_4bit=True

    - Datasets:
        - datasets       : HF datasets
        - zstandard y lz4: unzipper, used by Datasets

    - Tokenización:
        - tokenizers     : HF tokenizer
        - tiktoken       : OpenAI (ChatGPT) tokenizer
        - sentencepiece  : Google tokenizer
        - protobuf       : Google serializador

    - Diverse:
        - gensim: Classic NLP (Natural Language Processing) tasks like Word2Vec

