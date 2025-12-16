

# RAG with Amazon Laptop Data

This project demonstrates a Retrieval-Augmented Generation (RAG) workflow using a dataset of Amazon laptop listings. The notebook explores data preprocessing, text chunking strategies, and the generation of vector embeddings for efficient information retrieval.

## Table of Contents

  - [Overview](https://www.google.com/search?q=%23overview)
  - [Dataset](https://www.google.com/search?q=%23dataset)
  - [Workflow](https://www.google.com/search?q=%23workflow)
  - [Installation](https://www.google.com/search?q=%23installation)
  - [Usage](https://www.google.com/search?q=%23usage)

## Overview

The goal of this project is to process structured product data (CSV/JSON) and prepare it for a RAG-based system. It utilizes `LangChain` for text splitting and `ChromaDB` with `SentenceTransformers` for creating searchable vector embeddings.

## Dataset

The project uses an `amazon_laptop.csv` dataset(https://www.kaggle.com/code/talhabarkaatahmad/amazon-laptop-prices-cleaning-and-stats), which includes the following product details:

  * **Brand & Model**: e.g., Apple MacBook Air, MSI Vector.
  * **Specifications**: CPU, RAM, Hard Disk, Screen Size, and OS.
  * **Metrics**: Price, Rating, Total Sales, and Available Stock.

## Workflow

1.  **Data Loading**: Loads the raw CSV data using `pandas`.
2.  **Format Conversion**: Converts the CSV data into a JSON string to preserve the structured relationship of product attributes.
3.  **Text Splitting**:
      * **Recursive Character Splitting**: Initially breaks down the JSON data into manageable chunks (chunk size: 500).
      * **Token-Based Splitting**: Further refines chunks using `SentenceTransformersTokenTextSplitter` to ensure compatibility with embedding model token limits (256 tokens per chunk).
4.  **Vector Embeddings**: Uses `SentenceTransformerEmbeddingFunction` via `ChromaDB` to convert text chunks into numerical vectors for similarity searching.

## Installation

To run this notebook, you will need Python 3.11+ and the following libraries:

```bash
pip install pandas langchain chromadb sentence-transformers
```

## Usage

1.  Ensure your dataset is located at `/kaggle/input/amazon/amazon_laptop.csv` or update the path in the first cell.
2.  Run the cells sequentially to:
      - Convert the CSV to JSON.
      - Perform recursive and token-based chunking.
      - Generate and verify vector embeddings for the product data.

-----

### Key Components Used

  * **Pandas**: Data manipulation.
  * **LangChain**: Advanced text splitting utilities.
  * **ChromaDB**: Vector database for storing and querying embeddings.
  * **Sentence-Transformers**: Open-source models for generating high-quality text embeddings.
