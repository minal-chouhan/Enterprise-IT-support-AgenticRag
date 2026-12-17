
# Enterprise IT Support Agentic RAG Copilot

## 1. Project Overview

**Project Type:** End-to-End Agentic RAG Application / Forward Deployed Engineer (FDE) Project

**Technology Stack:**
- Python
- LangGraph
- LangChain
- FastAPI
- Pinecone
- Groq
- HuggingFace Embeddings
- Tavily Search
- HTML, CSS, JavaScript
- SQLite
- Docker

**Description:**

Enterprise IT Support Agentic RAG Copilot is an AI-powered internal IT support assistant designed to help employees find accurate answers from company documentation.

It uses Agentic Retrieval-Augmented Generation (Agentic RAG) to retrieve information from private company documents, evaluate the relevance of retrieved information, and decide whether to use internal knowledge or external web search.

Unlike traditional RAG, it uses LangGraph to make conditional decisions, rewrite queries, retry retrieval, and generate grounded answers.

## 2. Business Problem

Consider a fictional retail company called NovaRetail with approximately 3,000 employees.

The IT department maintains internal documents containing:
- VPN connection instructions
- Password reset policies
- Multi-factor authentication (MFA) policies
- Software installation guidelines
- Laptop troubleshooting guides
- IT service desk runbooks

Employees frequently create repetitive support tickets because they cannot find the correct information.

Traditional keyword-based search returns irrelevant results, while normal LLM chatbots may hallucinate answers.

### Example 1: Internal Knowledge

**Question:** How do I connect to the company VPN from home?

Expected behavior:
1. Search the private company knowledge base.
2. Retrieve relevant VPN documentation.
3. Evaluate the retrieved information.
4. Generate an answer using internal documents.
5. Avoid unnecessary internet searches.

### Example 2: External Knowledge

**Question:** What is the latest Microsoft Teams outage guidance?

Expected behavior:
1. Search the private company knowledge base.
2. Check whether the retrieved information is sufficient.
3. If insufficient, use Tavily web search.
4. Grade external search results.
5. Generate an answer with an external-source warning.

### Business Goals

1. Search trusted private knowledge first.
2. Evaluate retrieved information before generating answers.
3. Use web search when private information is insufficient.
4. Rewrite weak queries and retry retrieval.
5. Generate grounded answers.
6. Display the agent's decision-making process.
7. Allow authorized staff to upload new company documents.

## 3. Why This Is an FDE Project

A Forward Deployed Engineer does more than create an LLM notebook.

An FDE understands the customer's business problem and develops a complete working solution.

The project follows this process:

Customer Problem
    ↓
Discovery & Requirements
    ↓
Solution Architecture
    ↓
Data / Knowledge Integration
    ↓
Agentic RAG Development
    ↓
API Development
    ↓
User Interface
    ↓
Security + Audit + Testing
    ↓
Deployment
    ↓
Observe + Improve

## 4. System Architecture

```text
             Employee / User
                    |
                    v
          HTML / CSS / JavaScript
                 Web UI
                    |
                    | POST /api/chat
                    v
                 FastAPI
                    |
                    v
                LangGraph
            Agentic RAG Control
                    |
          +---------+---------+
          |                   |
          v                   v
     Private KB           Tavily Web
      Pinecone              Search
          |                   |
          +---------+---------+
                    |
                    v
                 Groq LLM
             Grounded Answer
```

### Component Responsibilities

**Frontend:** HTML, CSS and JavaScript provide the employee-facing interface.

**Backend:** FastAPI handles HTTP requests and communicates with the RAG workflow.

**Agent Workflow:** LangGraph controls routing, retrieval, grading, rewriting and answer generation.

**Private Knowledge Base:** Pinecone stores document embeddings and retrieves relevant information.

**External Search:** Tavily searches the web when private knowledge is insufficient.

**LLM:** Groq handles routing, grading, query rewriting and answer generation.

**Audit:** SQLite stores workflow decision information.

## 5. Agentic RAG Workflow

Traditional RAG:

Question → Retrieve → Generate

Agentic RAG:

Question → Route → Retrieve → Grade → Decide → Generate

### Step 1: Question Routing

The user submits a question.

The routing node determines whether the question is:
- A greeting or general conversation.
- An IT support question requiring retrieval.

Example:

User: Hello!

Route directly to the LLM.

User: How do I reset my company password?

Route to private knowledge retrieval.

### Step 2: Private Knowledge Retrieval

The system searches the company's private knowledge base using Pinecone.

The README identifies the HuggingFace embedding model:

`all-MiniLM-L6-v2`

It generates 384-dimensional embeddings.

The system retrieves relevant document chunks using semantic similarity.

### Step 3: Private Evidence Grading

The LLM evaluates whether retrieved documents are relevant and sufficient.

Two possible outcomes:

**GOOD**
- Retrieved information is relevant.
- Generate an answer using private company knowledge.

**WEAK**
- Retrieved information is insufficient.
- Move to external web search.

### Step 4: External Web Search

The system uses Tavily when internal knowledge is insufficient.

Tavily searches the internet and retrieves relevant external information.

### Step 5: Web Evidence Grading

The LLM evaluates the retrieved web results.

**GOOD:** Generate an answer using external information.

**WEAK:** Move to query rewriting.

### Step 6: Query Rewriting

The LLM rewrites vague or poorly structured questions to improve retrieval.

Example:

Original:
"My work communication app is acting strange after the new update."

Rewritten:
"Troubleshooting Microsoft Teams application issues after a software update."

### Step 7: Retry Mechanism

The rewritten query is used to retry retrieval.

A retry guard prevents infinite loops.

If the maximum retry limit is reached and evidence is still insufficient, the system returns an insufficient-evidence response.

### Step 8: Answer Generation

The system generates a response using available relevant evidence.

Possible answer sources:
- Private company knowledge.
- External web information.
- Direct conversational responses.

The application also displays a trace of the decisions made.

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangGraph | Stateful agent workflow |
| LangChain | LLM and retrieval integrations |
| Groq | LLM for routing, grading and generation |
| HuggingFace | Embedding model |
| all-MiniLM-L6-v2 | 384-dimensional embeddings |
| Pinecone | Vector database |
| Tavily | External web search |
| FastAPI | Backend REST API |
| HTML/CSS/JavaScript | Frontend |
| SQLite | Audit logging |
| Docker | Application packaging |

## 7. Project Folder Structure

```text
FDE_Agentic_RAG_IT_Copilot/
│
├── app/
│   ├── api/
│   │   └── routes.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   └── logging.py
│   │
│   ├── rag/
│   │   ├── state.py
│   │   ├── vectorstore.py
│   │   └── workflow.py
│   │
│   ├── services/
│   │   ├── audit.py
│   │   └── ingestion.py
│   │
│   └── main.py
│
├── data/
│   └── sample_kb/
│       ├── company_it_handbook.md
│       └── service_desk_runbook.md
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
│
├── templates/
│   └── index.html
│
├── tests/
│   └── test_ingestion.py
│
├── uploads/
│
├── .env.example
├── .dockerignore
├── .gitignore
├── Dockerfile
├── ingest_sample_kb.py
├── requirements.txt
├── run.py
└── README.md
```

### Important Files

**app/api/routes.py**
- Chat API
- Health API
- Document ingestion API

**app/core/config.py**
- Environment configuration
- Application settings

**app/core/logging.py**
- Logging configuration

**app/rag/state.py**
- LangGraph state
- Structured decisions

**app/rag/vectorstore.py**
- Pinecone connection
- Embedding generation
- Vector retrieval

**app/rag/workflow.py**
- Agentic RAG graph
- Workflow nodes
- Conditional edges
- Workflow execution

**app/services/audit.py**
- SQLite audit logging

**app/services/ingestion.py**
- Document loading
- Text extraction
- Chunking
- Indexing

**app/main.py**
- FastAPI application initialization

**ingest_sample_kb.py**
- Loads sample documents into Pinecone

**run.py**
- Starts the application

## 8. Environment Configuration

Create a `.env` file in the project root.

```env
# LLM API Keys
GROQ_API_KEY=your_groq_api_key
OPENAI_API_KEY=your_openai_api_key

# External Search
TAVILY_API_KEY=your_tavily_api_key

# Vector Database
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=fde-it-support-rag
PINECONE_NAMESPACE=company-it-kb

# LLM Models
GROQ_MODEL=openai/gpt-oss-20b
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

# Security
ADMIN_API_KEY=change-me-in-production

# Application Settings
APP_ENV=development
```

**Important Security Notes:**
1. Never commit `.env` to GitHub.
2. Change the default ADMIN_API_KEY.
3. Use environment variables instead of hardcoding secrets.
4. Restrict API key access to authorized services.

**Note:** The README lists all-MiniLM-L6-v2 as the main HuggingFace embedding model but also specifies text-embedding-3-small in the environment reference. Verify the actual implementation before choosing the model and Pinecone index dimension.

## 9. Document Ingestion Pipeline

The application supports uploading:

- PDF
- TXT
- MD
- DOCX

### Ingestion Workflow

```text
Company Document
       |
       v
Document Upload
       |
       v
File Validation
       |
       v
Document Loading
       |
       v
Text Extraction
       |
       v
Recursive Chunking
       |
       v
Embedding Generation
       |
       v
Pinecone Indexing
       |
       v
Available for Retrieval
```

### Explanation

**Document Loading:** Extracts text from uploaded documents.

**Chunking:** Splits large documents into smaller text sections.

**Embedding Generation:** Converts text chunks into numerical vectors.

**Pinecone Indexing:** Stores vectors and associated metadata.

**Retrieval:** Makes newly uploaded document information available for future questions.

## 10. Installation and Execution

### Step 1: Create Virtual Environment

```bash
python -m venv venv
```

### Step 2: Activate Virtual Environment

Windows:

```powershell
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment

Create a `.env` file and add the required API keys.

### Step 5: Ingest Sample Documents

```bash
python ingest_sample_kb.py
```

### Step 6: Run Application

```bash
python run.py
```

### Step 7: Open Application

Frontend:

http://127.0.0.1:8000

FastAPI Swagger Documentation:

http://127.0.0.1:8000/docs

## 11. API Endpoints

### GET /api/health

Purpose:
Checks whether the application is running.

### POST /api/chat

Purpose:
Accepts a user's question and executes the Agentic RAG workflow.

Request:

```json
{
  "question": "How do I reset my company password?"
}
```

Response:

```json
{
  "answer": "Follow the company password reset procedure...",
  "source_used": "private_kb",
  "trace": [
    "Router → KB",
    "Private KB retrieval → 4 chunks",
    "KB evidence grade → GOOD",
    "Answer generation → PRIVATE KB"
  ],
  "citations": []
}
```

Response fields:

- answer: Generated answer.
- source_used: Source used to generate the response.
- trace: Workflow decision history.
- citations: Source references, when available.

### POST /api/ingest

Purpose:
Uploads and indexes new company documents.

Security:
Requires an `X-Admin-Key` request header.

## 12. Classroom Demo Scenarios

### Demo A: Private KB Success

Question:

"How do I connect to the company VPN from home?"

Expected workflow:

```text
Router → KB
    ↓
Private KB Retrieval
    ↓
KB Grade → GOOD
    ↓
Generate Private KB Answer
```

Teaching Point:

Trusted internal knowledge is preferred. No unnecessary public web search is performed.

### Demo B: Company Policy Question

Question:

"Can IT support ask me to share my MFA code?"

Expected behavior:

The system retrieves the internal handbook, which says employees must never share passwords or MFA codes with support personnel.

Teaching Point:

RAG allows the LLM to answer using company-specific information.

### Demo C: External Information

Question:

"What is the latest Microsoft Teams outage guidance?"

Expected workflow:

```text
Router → KB
    ↓
Private KB Retrieval
    ↓
KB Grade → WEAK
    ↓
Tavily Search
    ↓
Web Grade → GOOD
    ↓
Generate Web Answer
```

Teaching Point:

The system uses external search when internal information is insufficient.

### Demo D: Query Rewriting

Question:

"My work communication app is acting strange after the new update. What should I do?"

Expected behavior:

The agent rewrites the query and retries retrieval if the original searches fail.

Teaching Point:

Query rewriting improves retrieval quality.

### Demo E: Direct Conversation

Question:

"Hello!"

Expected workflow:

```text
Router → DIRECT
    ↓
Direct Answer
```

Teaching Point:

Not every message requires a vector database search.

## 13. Document Upload and Administration

The application provides an Add Company Document feature.

Authorized administrators can upload documents using the configured ADMIN_API_KEY.

Supported formats:
- PDF
- TXT
- MD
- DOCX

Workflow:

```text
Administrator Upload
        ↓
File Validation
        ↓
Document Loading
        ↓
Recursive Chunking
        ↓
Embedding Generation
        ↓
Pinecone Indexing
        ↓
Available for Retrieval
```

New company documents become available without requiring modifications to the Python source code.

## 14. Security and Deployment

The project includes:
- Dockerfile
- .dockerignore
- .gitignore
- Environment-based configuration
- Protected document ingestion endpoint

Security practices:

1. Never expose API keys.
2. Never commit `.env`.
3. Use secure administrator credentials.
4. Restrict access to ingestion endpoints.
5. Use Docker for reproducible deployment.

## 15. Important Agentic RAG Concepts

| Concept | Purpose |
|---|---|
| Document Loading | Extracts document text |
| Chunking | Splits documents into smaller sections |
| Embeddings | Converts text into vectors |
| Vector Database | Stores embeddings |
| Semantic Retrieval | Finds relevant information |
| Question Routing | Selects the workflow path |
| Relevance Grading | Evaluates retrieved evidence |
| Conditional Edges | Controls workflow decisions |
| Query Rewriting | Improves weak queries |
| Web Search | External information fallback |
| Retry Mechanism | Repeats retrieval |
| Grounded Generation | Generates evidence-based answers |
| Audit Logging | Tracks workflow decisions |

## 16. Traditional RAG vs Agentic RAG

| Traditional RAG | Agentic RAG |
|---|---|
| Retrieve and generate | Retrieve, evaluate and decide |
| Mostly fixed pipeline | Conditional workflow |
| May use weak context | Grades retrieved evidence |
| Limited retry behavior | Query rewriting and retries |
| Usually predefined source | Chooses private KB or web |
| Less workflow control | More control and transparency |

### Main Takeaway

The main innovation is not simply connecting an LLM with Pinecone.

It is introducing a decision-making layer that determines:

1. Whether the question needs retrieval.
2. Which knowledge source should be used.
3. Whether retrieved evidence is sufficient.
4. Whether the query should be rewritten.
5. Whether retrieval should be retried.
6. Whether the system can generate a grounded answer.

## 17. Repository Information

**Repository:** Enterprise-IT-Support-Agentic-RAG-Copilot

**Author:** Bappy Ahmed (@entbappy)

**License:** Apache 2.0

**GitHub:** https://github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot

---

## 18. Important Files to Study for Understanding the Implementation

The most important implementation files are:

1. `app/rag/state.py` — Understand LangGraph state.
2. `app/rag/vectorstore.py` — Understand embeddings and Pinecone retrieval.
3. `app/rag/workflow.py` — Understand the complete Agentic RAG workflow.
4. `app/services/ingestion.py` — Understand document processing.
5. `app/api/routes.py` — Understand API integration.
6. `app/services/audit.py` — Understand workflow logging.

**Note:** This documentation is based on the repository README. Exact implementation details such as grading prompts, chunk sizes, similarity thresholds, retry limits and conditional-edge functions must be verified from the source code.
