# Autonomous Multi-Agent GraphRAG

An enterprise-grade autonomous multi-agent GraphRAG engine. This project leverages a fleet of specialized LangGraph agents to process unstructured text and build live knowledge graphs in Neo4j, enabling advanced hybrid retrieval (graph + vector) for highly accurate question answering.

## 🚀 Features

* **Multi-Agent Orchestration:** Specialized agents handle Ingestion, Triage, Knowledge Architecture, and Master QA.
* **Live Knowledge Graphs:** Automatically extracts entities and relationships into Neo4j.
* **Hybrid RAG:** Combines vector similarity search (ChromaDB) with graph traversal (Neo4j) for deep, context-aware answers.
* **CLI Interface:** Simple, unified command-line tool for ingestion and querying.

## 📋 Prerequisites

* [Docker Desktop](https://www.docker.com/products/docker-desktop/) (must be running)
* Python 3.9+
* API Keys for LLM (e.g., OpenRouter API key)

## 🛠️ Setup & Configuration

1. **Clone the repository and set up your virtual environment:**
   ```bash
   git clone https://github.com/Nalam-Karthik/autonomous-multi-agent-graphrag
   cd multi-agent
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure Environment Variables:**
   Create a `.env` file in the root directory by copying `.env.example`. **Never commit your `.env` file to version control.**

   ```env
   # Example .env configuration
   WORKER_MODEL=openrouter/free
   ORCHESTRATOR_MODEL=openrouter/free
   OPENROUTER_API_KEY=your_api_key_here

   # ---- Neo4j ----
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=graphragpassword
   NEO4J_WITH_GDS=false

   # ---- ChromaDB ----
   CHROMA_HOST=localhost
   CHROMA_PORT=8000
   CHROMA_IN_MEMORY=false
   CHROMA_COLLECTION=graphrag_docs

   # ---- App ----
   EMBEDDING_MODEL=all-MiniLM-L6-v2
   LOG_LEVEL=INFO
   ```

## 💻 Usage

All commands should be run from the root directory of the project. The `src/` directory is automatically added to the path by `main.py`.

### 1. Start the Backend Services
Ensure Docker Desktop is open and the engine is running, then spin up the Neo4j and ChromaDB services:
```bash
docker compose up -d
```

### 2. Ingesting Documents
You can ingest data directly via text or by pointing to a file. The agents will autonomously parse the data, extract entities, and update the knowledge graph and vector store.

**From direct text:**
```bash
python src/main.py ingest --text "Acme Corporation, based in San Francisco, announced a new API. Customer feedback was mostly negative; Jane Doe reported the API crashes on login. The issue was filed on March 3rd." --id d3
```

**From a text file:**
```bash
python src/main.py ingest --file path/to/doc.txt --id doc1
```

### 3. Querying the Graph (Hybrid RAG)
Ask questions against your ingested documents. The engine traverses the Neo4j graph and searches the vector passages to formulate a precise answer.
```bash
python src/main.py ask --id d3 --question "Who reported the issue and what was the sentiment?"
```

*Note: You may see a HuggingFace warning (`HF_TOKEN`) when running the ingest or ask commands. This is normal behavior when utilizing the local `all-MiniLM-L6-v2` embedding model.*
