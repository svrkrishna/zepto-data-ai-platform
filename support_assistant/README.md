# Zepto Support Assistant

## Overview

This module implements a Zepto customer-support assistant using local embeddings, ChromaDB, LangGraph, Pydantic, and FastAPI.

The application supports deterministic mock mode, so the complete workflow can be demonstrated without requiring a paid LLM API key.

## Features

- 8 local Zepto policy documents
- SentenceTransformer embeddings using `all-MiniLM-L6-v2`
- ChromaDB vector store with cosine similarity
- Top-3 policy document retrieval
- LangGraph-based workflow
- Intent classification
- Policy-question and general-question routing
- Structured Pydantic output validation
- FastAPI `POST /ask` endpoint
- Mock LLM mode for deterministic testing
- Optional real-LLM retry/validation path
- Docker support

## Project Structure

```text
support_assistant/
├── docs/
│   ├── doc_01.txt
│   ├── doc_02.txt
│   ├── doc_03.txt
│   ├── doc_04.txt
│   ├── doc_05.txt
│   ├── doc_06.txt
│   ├── doc_07.txt
│   └── doc_08.txt
├── main.py
├── requirements.txt
├── Dockerfile
└── README.md
```

The `chroma_db/` directory is generated automatically when the application builds the local vector store.

## LangGraph Workflow

The support assistant uses the following workflow:

```text
START
  |
  v
classify_intent
  |
  +---------------------+
  |                     |
  v                     v
policy_question     general_question
  |                     |
  v                     v
retrieve_and_answer direct_answer
  |                     |
  +----------+----------+
             |
             v
            END
```

### classify_intent

Classifies the incoming customer query.

In mock mode, Zepto-policy keywords are used for deterministic classification.

### retrieve_and_answer

For policy questions:

1. Creates an embedding for the query.
2. Retrieves the top 3 relevant policy documents from ChromaDB.
3. Generates a response using the retrieved context.
4. Returns the answer, sources, and confidence.

### direct_answer

For questions outside the Zepto policy scope, the assistant returns:

```text
I can only answer questions about Zepto policies right now.
```

## Structured Prompt

The project includes a structured prompt with:

- ROLE
- CONTEXT
- TASK
- FORMAT
- LENGTH
- Negative constraints
- Few-shot example

The prompt instructs the assistant to answer only from retrieved Zepto policy context and not invent policies, fees, timelines, or benefits.

## Mock Mode

Mock mode is enabled by default.

```text
MOCK_LLM=1
```

This allows the complete application workflow to run without a paid LLM API key.

Policy retrieval still uses real local embeddings and ChromaDB.

## Installation

Create a Python virtual environment and activate it.

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the Application

Start FastAPI with:

```powershell
python -m uvicorn main:app --reload --port 8000
```

Open the Swagger API documentation in the browser:

```text
http://127.0.0.1:8000/docs
```

## API Endpoint

### POST /ask

Example request:

```json
{
  "query": "What is Zepto's delivery fee?"
}
```

Example response:

```json
{
  "answer": "Based on the retrieved context: Zepto delivers grocery and household essentials...",
  "sources": [
    "doc_01",
    "doc_03",
    "doc_05"
  ],
  "confidence": 1.0
}
```

For a question outside the Zepto policy scope:

```json
{
  "query": "Who won the cricket match yesterday?"
}
```

the API returns:

```json
{
  "answer": "I can only answer questions about Zepto policies right now.",
  "sources": [],
  "confidence": 1.0
}
```

## Response Validation

Responses are validated using Pydantic.

The response contains:

- `answer` - generated answer
- `sources` - IDs of retrieved policy documents
- `confidence` - value between 0.0 and 1.0

## Docker

Build the Docker image from the `support_assistant` directory:

```bash
docker build -t zepto-support-assistant .
```

Run the container:

```bash
docker run -p 8000:8000 zepto-support-assistant
```

Then open:

```text
http://127.0.0.1:8000/docs
```

## Example Verification

The implementation was tested with both policy and non-policy questions.

Policy question:

```text
What is Zepto's delivery fee?
```

The LangGraph workflow classified it as a policy question and retrieved relevant documents from ChromaDB.

Non-policy question:

```text
Who won the cricket match yesterday?
```

The workflow routed it to `direct_answer` and returned the expected out-of-scope response.