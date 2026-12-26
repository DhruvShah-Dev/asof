#### AI in this app

AsOf uses AI to read your question, find relevant text, write explanations and label edits. Text marked **AI-assisted** may have been written by an AI model.

| Model | Used for | Licence |
|---|---|---|
| Qwen3.5 4B | Reading questions and writing explanations | Apache 2.0 |
| Qwen3 Embedding 0.6B | Searching by meaning | Apache 2.0 |
| A fine-tuned version of ModernBERT, if installed | Labelling edits | ModernBERT is Apache 2.0 |

#### Data

- Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). UK legislation was used to build and test AsOf. It is not an official source of law.
- The test questions come from [VersionQA-Legal](https://huggingface.co/datasets/VersionRAG/VersionQA-Legal) (CC BY 4.0). Results use 463 held-out questions, with changes and marking described in the project files.
- [GitHub site policies](https://github.com/github/site-policy) (CC0) were used to train and test the edit labels.

#### Software

AsOf is under the [MIT License](https://github.com/DhruvShah-Dev/asof/blob/main/LICENSE). It is built with Streamlit (Apache 2.0), LangGraph and LangChain (MIT), Pydantic (MIT), NumPy (BSD and others), pypdf (BSD), python-docx (MIT) and SQLite (public domain). Each belongs to its owners and keeps its own licence.

The idea comes from the [VersionRAG paper](https://arxiv.org/abs/2510.08109) and its [MIT-licensed code](https://github.com/jofulab/versionrag). AsOf is a separate project and is not endorsed by its authors.
