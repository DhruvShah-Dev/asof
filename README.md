# AsOf: which version of a rule applied, and what changed since?

[![tests](https://github.com/DhruvShah-Dev/asof/actions/workflows/tests.yml/badge.svg)](https://github.com/DhruvShah-Dev/asof/actions/workflows/tests.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](requirements.txt)
[![LangGraph](https://img.shields.io/badge/workflow-LangGraph-1C3C3C.svg)](src/asof/graph.py)
[![Ollama](https://img.shields.io/badge/models-local%20with%20Ollama-black.svg)](https://ollama.com)
[![ModernBERT](https://img.shields.io/badge/fine--tuned-ModernBERT-orange.svg)](src/asof/train.py)
[![Streamlit](https://img.shields.io/badge/app-Streamlit-FF4B4B.svg)](app.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A private assistant that finds the version of a policy, contract or law that applied on a date, and shows what changed.**

Policies, contracts and laws get rewritten. If you booked in March, the refund rule from July may not be yours. Ordinary AI search mixes old and new versions together and can quote the wrong one with full confidence.

AsOf reads two or more versions of a document. Ask a question with a date, and it shows the exact clause, the version it came from, and what changed later. If the versions do not answer the question, it is built to say so. Everything runs on your own computer.

**[Watch the demo video](docs/demo.mp4)** (1 min 43 s, captions, no sound). It shows real answers at normal speed, with the AI models already loaded.

![AsOf answering a question about a booking made on 3 March 2025. It shows the refund clauses in force on that date and a timeline with the version it used.](docs/images/demo.png)

[Result](#result) | [Limits](#what-it-does-not-do-well) | [How it works](#how-it-works) | [Can the scores be trusted?](#can-the-scores-be-trusted) | [Privacy](#privacy) | [Terms](#terms-and-disclaimer) | [Try it](#try-it) | [Test protocol](PROTOCOL.md)

## Result

**On 463 hidden questions about UK law, AsOf answered 78% correctly. Ordinary AI search (RAG) with the same small model answered 30%, or 34% when it could also see each version's date.**

![Bar chart of correct answers by question type for ordinary RAG, ordinary RAG with version labels, and AsOf.](docs/results.svg)

| | Correct | 95% range |
|---|---|---|
| Ordinary RAG | 137 of 463 (30%) | 26-34% |
| Ordinary RAG with version labels | 159 of 463 (34%) | 30-39% |
| **AsOf** | **360 of 463 (78%)** | 74-81% |

- **The lead over the stronger RAG is 43 points** (95% range 38 to 50).
- **It is not only from easy questions.** 75 questions just ask which versions exist, which is simple for a database. Without them the scores are 73% for AsOf, and 33% and 38% for the two RAG systems.
- **It is not from showing extra text.** AsOf also shows the clause it quotes. When only its written words are marked, it scores the same (363 of 463).
- **The questions are public.** They come from the [VersionRAG](https://arxiv.org/abs/2510.08109) benchmark. The 463 were kept aside while building, and the settings were frozen before the test. See the [protocol](PROTOCOL.md).

### What the test caught

The first run also exposed a serious bug. On some dated questions the small model decided the date did not matter, and AsOf quietly used a later version. That is the exact mistake it exists to prevent.

I kept the scores above as they were, fixed the cause in code, and tested the fix on new questions.

| | First run | After the fix, new questions |
|---|---|---|
| Date questions handled correctly | 76 of 101 | 100 of 100 |
| Wrong version used | 7 | 0 |
| Everyday policy questions answered correctly | 14 of 30 | 19 of 30 |
| Questions the policy does not cover, refused | 27 of 30 | 24 of 30 |

The date test checks that the right version was used, or that AsOf rightly asked or refused. It does not check the explanation. For 10 of the 100, AsOf only quoted the clause because it could not explain it reliably. The two columns use different questions, so small differences between them may be chance.

I also ran the 463 questions again with the fix, to make sure nothing else broke. The score was the same: 360. That run is only a safety check, because I had already seen the first results.

## What it does not do well

- **Working out personal situations.** On everyday questions it was right only about 6 times in 10. The version and quote were right, but the small model sometimes misread a time limit or a condition. **Read the quote, not just the explanation.**
- **Refusing every time it should.** It answered 6 of 30 questions the policy did not cover, although several of those answers did say the policy was silent.
- **Questions with several parts.** 57% correct.
- **Hidden effects.** Sometimes a clause keeps its words but its meaning changes, because a definition elsewhere was edited. AsOf found 22 of 38 such cases in made-up policies. On real law, only 16 of 60 flags I sampled mattered. They are shown as optional hints.
- **Scanned PDFs** are refused, because there is no text to read.

It is a reading aid, not legal advice. It only knows the versions you give it.

## How it works

**Code decides the dates, versions, differences and quotes. The AI model only reads the question, picks the lines that answer it, and explains them.** So a quote cannot be invented.

```mermaid
flowchart LR
  F[Your files] --> P[Split into clauses]
  P --> D[(SQLite: versions,<br>clauses, changes)]
  Q[Question] --> U[Understand]
  U --> L[Find the version<br>for the date]
  D --> L
  L --> A[What applied]
  L --> C[What changed]
  L --> W[When it changed]
  L --> R[Ask or refuse]
  A --> K[Check numbers<br>and quotes]
  C --> K
  W --> K
  K --> O[Answer with<br>exact clause]
```

| Part | Used for |
|---|---|
| **RAG** | Finds clauses by keyword and by meaning, only inside the right version |
| **LangGraph** | Sends each question down the right path, with checks on the way |
| **Fine-tuned ModernBERT** | Labels each edit as a rule change, wording only, or not sure |
| **Qwen3.5 4B, through Ollama** | Reads the question and explains the clause, on a 6 GB graphics card |
| **SQLite** | Stores everything in one file. No server needed |

A typical answer took about 7 seconds.

![The list of changes between versions. Each edited clause is shown before and after, with the changed words highlighted and a label such as "Rule change".](docs/images/changes.png)

*Every edit between versions, side by side, with a label from the fine-tuned model. In the opened edits, the first two labels are right. The third is a mistake: only the wording changed. The app would rather raise a false alarm than miss a real change.*

### The fine-tuned model

Most edits in a policy do not matter. The classifier separates real rule changes from new wording. It was trained on 1,224 real edits to UK law and GitHub policies and 700 made-up ones, then tested on 199 real edits from documents it had not seen.

| | Agrees with the labels | Missed: rule changes called "wording only" | False alarms: wording called a rule change |
|---|---|---|---|
| Simple rules | 75% | 14% | 46% |
| Qwen3.5 4B, not fine-tuned | 75% | 6% | 59% |
| **Fine-tuned** | **83%** | 12% | 26% |
| **Fine-tuned, may say "not sure"** (used in the app) | 77% | **4%** | 20% |
| Claude Sonnet 5.6 | 91% | 2% | 23% |

"Not sure" was used for 14% of edits and counts as a miss in the first column.

**No person made these labels.** Claude Sonnet drafted the training labels and Claude Opus labelled the test edits without seeing them. The two may share blind spots, so the scores could be too kind. [The guide](labels/GUIDE.md) and `label_app.py` let anyone label the test set by hand.

### What does staying local cost?

I ran 100 of the test questions through AsOf again, with Claude Opus 5.6 in place of the small model. It got 87 right, against 75 for the local model. Private documents would then leave your computer, so the app does not offer this.

## Can the scores be trusted?

- **Marking.** Claude Sonnet compared each answer with the answer key. I first checked it on 306 answers that the VersionRAG authors had marked by hand, and it agreed on 94%. That check used software questions, not law.
- **Second look.** Claude Opus reviewed 30 random marks from the main test and agreed with all 30.
- **Answer key.** At least one key answer is wrong. I left it, and it counts against AsOf in development.
- **Not comparable with the paper.** The paper reports 24.5% for ordinary RAG and 74.8% for its own system on the same legal questions, but with a different model and marking.
- **One field.** The main test is UK law only.

Every number here can be rebuilt from saved answers with `python -m asof.evaluate`.

## Privacy

The app sends nothing to the internet. It talks only to Ollama on your own machine, and tracing and usage statistics are off. A test answers a question with every outside connection blocked. Your files stay in `data/`, with a delete button.

Claude was used only to build and score the project, on public or made-up text.

## Terms and disclaimer

AsOf is a free reading aid. **It is not legal advice, not an official source of law, and it can be wrong.** Check every answer against the original document, and speak to a qualified professional about any decision that matters.

The app shows these points and asks you to agree before the first use.

- [Terms of use](legal/terms.md)
- [Privacy notice](legal/privacy.md)
- [AI and licences](legal/notices.md)

These pages were not written or reviewed by a lawyer.

## Try it

You need Python 3.11 and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
streamlit run app.py
```

It opens with an example: three versions of booking terms from a made-up travel company. Without the trained classifier, the app labels edits with simple rules instead.

<details>
<summary>Repeat the tests</summary>

```bash
export PYTHONPATH=src
python -m asof.fetch                              # public benchmark
python -m asof.index vectors                      # AsOf
python -m asof.baseline                           # ordinary RAG
python -m asof.run test asof plain labelled       # a few hours on a laptop
python -m asof.judge test asof plain labelled     # needs Claude Code, signed in
python -m asof.evaluate && python -m asof.chart
pytest -q
```

To train the classifier: `pip install -r requirements-train.txt`, then `python -m asof.edits law`, `python -m asof.edits policy`, `python -m asof.edits build`, `python -m asof.label` and `python -m asof.train`.
</details>

## Project map

| Path | What is there |
|---|---|
| [app.py](app.py) | The app |
| [src/asof/ui.py](src/asof/ui.py) | The look of the app |
| [legal/](legal) | Terms, privacy notice and licences |
| [src/asof/dates.py](src/asof/dates.py) | Finds the version for a date |
| [src/asof/changes.py](src/asof/changes.py) | Compares versions |
| [src/asof/retrieve.py](src/asof/retrieve.py) | Search |
| [src/asof/graph.py](src/asof/graph.py) | The LangGraph workflow and its checks |
| [src/asof/train.py](src/asof/train.py) | Fine-tuning |
| [questions/](questions), [labels/](labels) | Test questions and edit labels |
| [results/](results) | Every saved answer and mark |
| [tests/](tests) | Automated tests |

## Credits

- [VersionRAG](https://github.com/jofulab/versionrag) (MIT) for the idea and the [question set](https://huggingface.co/datasets/VersionRAG/VersionQA-Legal) (CC BY 4.0).
- UK legislation: contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- [GitHub site policies](https://github.com/github/site-policy) (CC0) and [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) (Apache 2.0).
- Built with help from [Claude Code](https://claude.com/claude-code).

Code is under the [MIT License](LICENSE).
