# Text Summarizer using BART-base

An abstractive text summarization application built using **BART-base, PyTorch, and Hugging Face Transformers**. The application generates concise summaries from lengthy text, articles, documents, and conversations using a fine-tuned Transformer model.

It includes a FastAPI backend and a web interface, with support for long documents through a chunk-based Map-Reduce summarization approach.

---

## Overview

Text summarization is the process of reducing a large piece of text into a shorter version while preserving its important information and meaning.

This project implements **abstractive text summarization**, where the model understands the input context and generates new sentences to represent the key information rather than simply extracting existing sentences.

The project uses a fine-tuned BART-base model trained on the SAMSum dialogue summarization dataset.

Unlike basic summarization systems that process only a limited input length, this application implements chunk-based processing to handle longer documents.

---

## Features

- Abstractive text summarization using BART-base.
- Fine-tuned Transformer model.
- Support for lengthy articles and documents.
- Chunk-based Map-Reduce summarization.
- Overlapping text chunks to preserve contextual continuity.
- Three summary-length options:
  - Short
  - Medium
  - Detailed
- Beam Search for improved text generation.
- Duplicate sentence removal.
- Automatic CPU/GPU device detection.
- FastAPI backend.
- Web-based user interface.
- Model loading with fallback to the pretrained base model.
- API endpoints for summarization, model information, health checks, and sample inputs.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Transformer models and tokenization |
| BART-base | Abstractive summarization model |
| SAMSum | Training dataset |
| FastAPI | Backend API development |
| Uvicorn | ASGI server |
| Jinja2 | HTML template rendering |
| Pandas | Dataset handling |
| Regular Expressions | Text preprocessing |

---

## Dataset

The project uses the **SAMSum dataset**, introduced by researchers at Samsung R&D Institute Poland.

SAMSum is a dialogue summarization dataset containing messenger-style conversations along with their corresponding human-written summaries.

Each record consists of:

- **Dialogue:** Original conversation.
- **Summary:** Human-written summary of the conversation.

The model learns the relationship between lengthy conversations and their concise summaries through supervised fine-tuning.

Dataset sources:

- [SAMSum Dataset – Hugging Face](https://huggingface.co/datasets/samsum)
- [Original Research Paper](https://aclanthology.org/D19-5409/)

### Dataset Selection

The training notebook uses a sampled subset of the dataset:

- Training samples: 4,000
- Validation samples: 500

Random sampling with a fixed random state ensures reproducibility.

---

## Model Architecture

### BART-base

The project uses **BART (Bidirectional and Auto-Regressive Transformers)**, a sequence-to-sequence Transformer model developed by Facebook AI.

BART combines a bidirectional encoder with an autoregressive decoder.

**Encoder:**
- Receives the tokenized input text.
- Uses bidirectional self-attention to understand the context.
- Generates contextual representations of the input.

**Decoder:**
- Generates the summary token by token.
- Uses previously generated tokens and encoder representations.
- Applies attention mechanisms to produce meaningful output.

### Model Details

| Parameter | Description |
|---|---|
| Model | BART-base |
| Base checkpoint | facebook/bart-base |
| Architecture | Transformer Encoder-Decoder |
| Task | Abstractive Text Summarization |
| Framework | PyTorch |
| Model library | Hugging Face Transformers |

---

## Project Workflow

The application follows the workflow below:

1. **Input Text:** The user provides text through the web interface.
2. **Preprocessing:** Unnecessary whitespace, HTML tags, and line breaks are cleaned.
3. **Tokenization:** The tokenizer converts text into numerical token IDs.
4. **Token Counting:** The application determines the input length.
5. **Chunking:** If the input exceeds the configured token window, it is divided into overlapping chunks.
6. **Map Phase:** Each chunk is independently summarized using BART.
7. **Combining:** Individual summaries are combined and duplicate sentences are removed.
8. **Reduce Phase:** If enabled and required, the combined summaries are further compressed.
9. **Output:** The final summary is returned to the user.

For shorter inputs, the application directly generates a summary without chunking.

---

## Long Text Summarization: Map-Reduce Approach

One of the important features of this project is its ability to process long documents.

Transformer models have limitations on the number of input tokens they can process at once. To address this, the application implements a chunk-based Map-Reduce approach.

### 1. Chunking

The input text is tokenized and divided into smaller sections.

Default configuration:

- Chunk size: 512 tokens
- Chunk overlap: 64 tokens

Overlapping helps preserve contextual continuity between neighboring chunks.

### 2. Map Phase

Each chunk is independently passed through the BART model.

The model generates a summary for every chunk.

### 3. Combining Summaries

The individual summaries are concatenated.

A sentence deduplication function removes repeated sentences while maintaining their original order.

### 4. Reduce Phase

The combined summaries can be summarized again to produce a more compact result.

The number of reduce rounds is configurable through `MAX_REDUCE_ROUNDS`.

**Note:** The default configuration sets `MAX_REDUCE_ROUNDS=0`, so additional reduction is disabled unless configured otherwise.

---

## Summary Length Options

Users can select the desired level of detail.

| Option | Description |
|---|---|
| Short | Produces a concise summary containing the main points. |
| Medium | Balances conciseness and information coverage. |
| Detailed | Produces a longer summary retaining more information. |

Each option uses different generation parameters, including minimum and maximum output tokens and length penalty.

---

## Text Generation

The application uses Beam Search for summary generation.

### Beam Search

Beam Search maintains multiple candidate sequences during generation instead of selecting only the highest-probability token at every step.

The application uses:

- Number of beams: 4
- Length penalty: Configurable
- No-repeat n-gram size: 3
- Early stopping: Enabled

These parameters help control the quality, length, and repetition of generated summaries.

---

## Backend Architecture

The application uses FastAPI to expose the summarization functionality through REST API endpoints.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the web interface. |
| GET | `/api/health` | Checks application and model status. |
| GET | `/api/model-info` | Returns model configuration and information. |
| GET | `/api/samples` | Returns sample input texts. |
| POST | `/api/summarize` | Accepts text and generates a summary. |

### Summarization API

**Endpoint:**

`POST /api/summarize`

The endpoint accepts input text and a summary-length preference.

The response includes:

- Generated summary
- Number of input tokens
- Number of output tokens
- Processing time
- Device used (CPU/GPU)
- Number of chunks processed
- Number of reduction rounds
- Whether the input was truncated

---

## Project Structure

```text
Text-Summarizer/
│
├── app/
│   ├── main.py
│   ├── config.py
│   ├── summarizer.py
│   ├── schemas.py
│   ├── samples.py
│   │
│   ├── templates/
│   │   └── index.html
│   │
│   └── static/
│       ├── css/
│       ├── js/
│       └── assets/
│
├── saved_summary_model/
│   └── Fine-tuned BART model files
│
├── text_summarizer.ipynb
├── requirements.txt
└── README.md
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Text-Summarizer
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Model

Place the fine-tuned BART model and tokenizer files inside:

```text
saved_summary_model/
```

The application uses the local fine-tuned model when available. If loading the local model fails, it falls back to the configured base model:

```text
facebook/bart-base
```

### 5. Run the Application

Start the FastAPI application using Uvicorn:

```bash
uvicorn app.main:app --reload
```

### 6. Access the Application

Open your browser and visit:

```text
http://127.0.0.1:8000
```

API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

---

## Configuration

The application provides configurable parameters through `config.py`.

| Parameter | Default | Purpose |
|---|---:|---|
| BASE_MODEL | facebook/bart-base | Fallback pretrained model |
| NUM_BEAMS | 4 | Beam Search candidates |
| CHUNK_TOKENS | 512 | Maximum tokens per chunk |
| CHUNK_OVERLAP | 64 | Overlapping tokens between chunks |
| MAX_CHUNKS | 64 | Maximum chunks per request |
| MAX_REDUCE_ROUNDS | 0 | Maximum reduction rounds |
| NO_REPEAT_NGRAM_SIZE | 3 | Prevents repeated n-grams |

Configuration values can also be overridden using environment variables.

---

## Future Improvements

- Add ROUGE-based evaluation for quantitative performance measurement.
- Improve summarization quality for different document types.
- Support additional pretrained summarization models.
- Optimize inference speed and memory consumption.
- Deploy the application to a cloud platform.
- Add downloadable summaries in PDF and TXT formats.
- Improve handling of extremely long documents.

---

## Acknowledgements

- [Hugging Face](https://huggingface.co/) for the Transformers library and pretrained models.
- [SAMSum Dataset](https://huggingface.co/datasets/samsum) for dialogue summarization data.
- [PyTorch](https://pytorch.org/) for the deep learning framework.
- [FastAPI](https://fastapi.tiangolo.com/) for backend development.

---

## License

This project is developed for educational and academic purposes.