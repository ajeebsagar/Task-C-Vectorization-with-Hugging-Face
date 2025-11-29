# Task C - Vectorization with Hugging Face

This implementation uses the `intfloat/e5-small-v2` model from Hugging Face to perform similarity search on text sentences.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the main script:
```bash
python vectorization_task.py
```

## Features

- Downloads and loads the `intfloat/e5-small-v2` model using sentence-transformers
- Extracts text from PDF files (or uses example sentences if PDF not found)
- Creates embeddings for 3-5 sentences
- Performs similarity search given a query string
- Returns the most relevant sentences with similarity scores

## How it works

1. The model is downloaded automatically on first run
2. Text is extracted from `sample.pdf` (if available) or uses example sentences
3. Sentences are embedded using the e5-small-v2 model
4. Query strings are embedded and compared using cosine similarity
5. Top-k most relevant sentences are returned

## Note

The e5 model requires special prefixes:
- Use `"query: "` prefix for search queries
- Use `"passage: "` prefix for documents/sentences to be searched

