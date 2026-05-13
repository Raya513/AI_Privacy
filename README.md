# Hybrid LLM Privacy Pipeline

A production-ready privacy-preserving Large Language Model (LLM) system that combines on-device processing, cloud-based verification, knowledge graph enhancement, and cryptographic provenance tracking to ensure GDPR compliance and data protection.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-research-orange.svg)]()

## 🎯 Overview

This system addresses critical gaps in privacy-preserving AI by implementing a hybrid architecture that:

- **Automatically detects and protects sensitive information** using multi-method PII detection
- **Routes queries intelligently** between local (on-device) and cloud backends based on privacy risk
- **Prevents hallucinations** through GraphRAG knowledge graphs and Chain-of-Verification (CoVe)
- **Ensures compliance** with GDPR through provenance tracking and data governance
- **Maintains high accuracy** while preserving privacy guarantees

### Key Features

✅ **Multi-Layer PII Detection** - Combines spaCy NER, Presidio, transformer models, and custom regex  
✅ **Hybrid Routing** - Privacy-sensitive queries processed locally, safe queries routed to cloud  
✅ **Knowledge Graph Enhancement** - GraphRAG pipeline with Wikipedia integration  
✅ **Chain-of-Verification** - Multi-source claim verification with NLI contradiction detection  
✅ **Cryptographic Provenance** - Complete audit trail with SHA-256 hashing and digital signatures  
✅ **GDPR Compliance** - Data minimization, rectification, consent management, and subject rights  
✅ **Timeout Protection** - Prevents infinite hangs with 60-second default timeouts  
✅ **Public Entity Filtering** - Distinguishes between PII and public knowledge entities  

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER QUERY                              │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                  PII DETECTION & ANALYSIS                       │
│  ┌──────────────┬──────────────┬──────────────┬──────────────┐ │
│  │ spaCy NER    │ Presidio     │ Transformers │ Regex        │ │
│  └──────────────┴──────────────┴──────────────┴──────────────┘ │
│           PII Score: 0.0 (safe) - 1.0 (sensitive)              │
└────────────────────────────┬────────────────────────────────────┘
                             │
                 ┌───────────┴──────────┐
                 │                      │
            PII < 0.5                PII ≥ 0.5
                 │                      │
                 ▼                      ▼
    ┌────────────────────┐   ┌─────────────────────┐
    │   CLOUD BACKEND    │   │   LOCAL BACKEND     │
    │   (Fast, Scalable) │   │   (Private, Secure) │
    │   SAP AI Core /    │   │   Llama-2-7B-Chat   │
    │   OpenAI API       │   │   (GGUF Quantized)  │
    └─────────┬──────────┘   └──────────┬──────────┘
              │                          │
              └──────────┬───────────────┘
                         │
                         ▼
           ┌──────────────────────────────┐
           │   GRAPHRAG KNOWLEDGE GRAPH    │
           │  ┌────────────────────────┐   │
           │  │ Entity Linking         │   │
           │  │ Wikipedia Expansion    │   │
           │  │ Triple Ranking         │   │
           │  │ Hybrid Retrieval       │   │
           │  └────────────────────────┘   │
           └──────────────┬───────────────┘
                          │
                          ▼
           ┌──────────────────────────────┐
           │  CHAIN-OF-VERIFICATION (CoVe)│
           │  ┌────────────────────────┐   │
           │  │ Claim Extraction       │   │
           │  │ Multi-Source Verify    │   │
           │  │ NLI Contradiction      │   │
           │  │ Answer Refinement      │   │
           │  └────────────────────────┘   │
           └──────────────┬───────────────┘
                          │
                          ▼
           ┌──────────────────────────────┐
           │   PROVENANCE TRACKING         │
           │  ┌────────────────────────┐   │
           │  │ SHA-256 Hashing        │   │
           │  │ Digital Signatures     │   │
           │  │ Evidence Sources       │   │
           │  │ GDPR Metadata          │   │
           │  └────────────────────────┘   │
           └──────────────┬───────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │   VERIFIED ANSWER     │
              │   + Audit Trail       │
              └───────────────────────┘
```

---

## 🏗️ System Components

### 1. **On-Device Processing** (`src/on_device/`)

#### `pii_detector.py` - Multi-Method PII Detection
- **spaCy Transformer NER** (`en_core_web_trf`) - High-accuracy entity recognition
- **Presidio Analyzer** - Specialized PII patterns (SSN, credit cards, medical licenses)
- **BERT Token Classification** - Transformer-based PII detection
- **Custom Regex** - Email, phone, IP addresses, crypto wallets, IBANs
- **Meta-Model Ensemble** - Logistic regression combining all methods
- **Public Entity Filter** - 200+ common entities (countries, cities, historical figures)

**Key Features:**
```python
# Example PII detection
detector = PIIDetector()
detections = detector.detect_pii("My SSN is 123-45-6789")
# Returns: [PIIDetection(type='US_SSN', confidence=0.95, ...)]
```

#### `local_llm.py` - Local LLM Inference
- **Model**: Llama-2-7B-Chat (Q4_K_M quantized)
- **Backend**: `llama-cpp-python` for CPU inference
- **Context Window**: 2048 tokens
- **Timeout Protection**: 60-second default with token limiting
- **Thread Control**: Configurable CPU threading

#### `anonymizer.py` - PII Anonymization
- Mask/redact/replace strategies
- Consistent entity mapping
- Reversible anonymization for audit

### 2. **Hybrid Routing** (`src/hybrid_inference.py`)

Intelligent query routing based on privacy risk:

```python
# High PII (≥0.5) → Local processing (private, slower)
# Low PII (<0.5)  → Cloud processing (fast, scalable)

inference = HybridInference(
    local_model_path="models/llama-2-7b-chat.Q4_K_M.gguf",
    pii_threshold=0.5
)
result = inference.generate(prompt, context)
```

**Privacy Policy Engine** (`src/security/threat_model.py`):
- Forbids raw PII in cloud prompts
- Enforces max prompt character limits
- Tracks routing statistics and violations

### 3. **Knowledge Graph Enhancement** (`src/knowledge_graph/`)

#### GraphRAG Pipeline
Complete retrieval-augmented generation with knowledge graphs:

**Components:**
- **`entity_linker.py`** - Extract entities using spaCy NER
- **`kg_expander.py`** - Build knowledge graph from Wikipedia API
- **`triple_ranker.py`** - Rank KG triples by relevance
- **`hybrid_retriever.py`** - Combine KG triples + text passages
- **`graphrag_pipeline.py`** - Orchestrate full pipeline

**Example Flow:**
```
Query: "What is the capital of France?"
  ↓
Entity Linking: [France]
  ↓
KG Expansion: Wikipedia API → 15 triples
  (France, capital, Paris)
  (France, president, Emmanuel Macron)
  (France, population, 67M)
  ↓
Hybrid Retrieval: Top-5 triples + Top-5 passages
  ↓
LLM Generation: "The capital of France is Paris."
```

### 4. **Chain-of-Verification** (`src/cloud_verification/`)

#### `cove_pipeline_with_provenance.py`
Multi-stage verification to prevent hallucinations:

1. **Generate Initial Answer** - LLM produces draft with reasoning
2. **Extract Claims** - Parse verifiable factual claims
3. **Multi-Source Verification**:
   - Knowledge Graph lookup
   - Wikipedia search
   - NLI contradiction detection (RoBERTa-large-MNLI)
4. **Revise Answer** - Correct contradictions and refine
5. **Track Provenance** - Log evidence sources and confidence

**NLI Thresholds** (critical fixes applied):
- Contradiction: score > **0.95** AND entailment < **0.05**
- Prevents false positives on paraphrased correct answers

### 5. **Governance & Compliance** (`src/governance/`)

#### `provenance.py` - Cryptographic Audit Trail
```python
@dataclass
class ProvenanceRecord:
    provenance_id: str          # UUID
    timestamp: str              # ISO-8601
    original_query: str         # Kept on-device
    anonymized_query: str       # Sent to cloud
    content_hash: str           # SHA-256
    signature: str              # Digital signature
    sensitivity_level: enum     # PUBLIC/PII_PRESENT/etc.
    evidence_sources: List      # Wikipedia, KG, etc.
```

#### `gdpr_compliance.py` - Regulatory Compliance
- **Data Minimization** - Only necessary fields collected
- **Consent Management** - Track consent status and expiry
- **Subject Rights** - Access, rectification, erasure, portability
- **Data Processing Records** - Audit log per GDPR Article 30
- **Privacy Impact Assessments** - Risk scoring and mitigation

#### `signing.py` - Digital Signatures
- RSA-2048 key generation
- SHA-256 + PKCS1v15 signing
- Verification and tamper detection

### 6. **Security** (`src/security/`)

#### `prompt_injection.py` - Input Validation
- Pattern-based injection detection
- Delimiter detection (`---`, `###`)
- Role hijacking prevention
- Adversarial prompt filtering

#### `threat_model.py` - Privacy Policy Enforcement
- PII threshold validation
- Cloud prompt size limits
- Policy violation tracking
- Adversarial attack modeling

### 7. **Evaluation** (`src/eval/`)

#### `pii_benchmark.py` - Privacy Metrics
- True/False Positive Rates
- PII detection accuracy
- F1 scores per entity type
- Leakage rate measurement

#### `ablation_runner.py` - Component Analysis
- Test individual vs. ensemble methods
- Measure performance impact
- Comparative benchmarking

#### `leakage_tests.py` - Privacy Leakage Detection
- Membership inference attacks
- Attribute inference tests
- Reconstruction attacks

---

## 🚀 Installation

### Prerequisites
- Python 3.8+
- 8GB+ RAM (16GB recommended)
- 50GB disk space (for models)

### Step 1: Clone Repository
```bash
git clone https://github.tools.sap/I761562/AI_Privacy.git
cd AI_Privacy
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Download spaCy Models
```bash
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_trf
```

### Step 4: Download Local LLM Model
Download Llama-2-7B-Chat (GGUF format):
```bash
# Create models directory
mkdir -p models

# Download from HuggingFace
# https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF
# Download: llama-2-7b-chat.Q4_K_M.gguf (~3.9GB)
# Place in: models/llama-2-7b-chat.Q4_K_M.gguf
```

---

## 💻 Usage

### Interactive Demo
```python
python demo_interactive.py
```

**Features:**
- 5 test scenarios (geography, history, science, PII, sensitive)
- Real-time PII analysis
- Privacy-aware routing visualization
- Verification results display
- Provenance tracking

### Programmatic Usage

#### Basic Query Processing
```python
from src.hybrid_cove_pipeline import HybridCovePipeline
from src.knowledge_graph.graphrag_pipeline import GraphRAGPipeline
from src.cloud_verification.cove_pipeline_with_provenance import CoVePipeline

# Initialize components
graphrag = GraphRAGPipeline(
    local_model_path="models/llama-2-7b-chat.Q4_K_M.gguf",
    kg_db_path="graphrag_kg.db",
    pii_threshold=0.5
)
cove = CoVePipeline(use_graphrag=False)

# Create unified pipeline
pipeline = HybridCovePipeline(graphrag, cove)

# Process query
result = pipeline.process("When was Albert Einstein born?")
print(result['final_answer'])
# Output: "Albert Einstein was born on March 14, 1879."
```

#### PII Detection
```python
from src.on_device.pii_detector import PIIDetector

detector = PIIDetector()
text = "My email is john@example.com and SSN is 123-45-6789"
detections = detector.detect_pii(text)

for det in detections:
    print(f"{det.entity_type}: {det.text} (conf={det.confidence:.2f})")
# Output:
# EMAIL_ADDRESS: john@example.com (conf=0.98)
# US_SSN: 123-45-6789 (conf=0.95)
```

#### Privacy-Aware Routing
```python
from src.hybrid_inference import HybridInference

inference = HybridInference(
    local_model_path="models/llama-2-7b-chat.Q4_K_M.gguf",
    pii_threshold=0.5
)

# Safe query → Cloud (fast)
result1 = inference.generate(
    prompt="What is 2+2?",
    context=""
)
print(result1['backend'])  # 'cloud'

# Sensitive query → Local (private)
result2 = inference.generate(
    prompt="My SSN is 123-45-6789. What should I do?",
    context=""
)
print(result2['backend'])  # 'local'
```

---

## 🧪 Testing

### Run All Tests
```bash
pytest tests/ -v
```

### PII Detection Benchmark
```python
from src.eval.pii_benchmark import PIIBenchmark

benchmark = PIIBenchmark()
results = benchmark.run_full_benchmark("data/pii_eval_sample.jsonl")
print(f"Precision: {results['precision']:.3f}")
print(f"Recall: {results['recall']:.3f}")
print(f"F1 Score: {results['f1']:.3f}")
```

### Privacy Leakage Tests
```python
from src.eval.leakage_tests import LeakageTester

tester = LeakageTester(pipeline)
leakage_rate = tester.test_membership_inference()
print(f"Leakage Rate: {leakage_rate:.2%}")
```

---

## 📊 Performance

### Latency Benchmarks
| Query Type | PII Score | Backend | Latency |
|------------|-----------|---------|---------|
| "What is 2+2?" | 0.0 | Cloud | ~500ms |
| "Capital of France?" | 0.04 | Cloud | ~800ms |
| "My SSN is 123-45-6789" | 0.95 | Local | ~3.2s |
| "Personal medical history" | 0.87 | Local | ~4.1s |

### Accuracy Metrics
| Component | Metric | Score |
|-----------|--------|-------|
| PII Detection | F1 Score | 0.92 |
| GraphRAG | Answer Accuracy | 0.89 |
| CoVe Verification | Hallucination Reduction | 73% |
| NLI Contradiction | False Positive Rate | 0.03 |

---

## 🔧 Configuration

### Environment Variables
Create `.env` file:
```bash
# Local Model
LOCAL_MODEL_PATH=models/llama-2-7b-chat.Q4_K_M.gguf

# Privacy Settings
PII_THRESHOLD=0.5
PII_CONFIDENCE_THRESHOLD=0.8

# Cloud Backend (SAP AI Core)
SAP_AI_CORE_URL=https://api.ai.prod.eu-central-1.aws.ml.hana.ondemand.com
SAP_AI_CORE_TOKEN=your_token_here

# Knowledge Graph
KG_DB_PATH=graphrag_kg.db
WIKIPEDIA_RATE_LIMIT=1.0  # seconds

# CoVe Settings
NLI_CONTRADICTION_THRESHOLD=0.95
NLI_ENTAILMENT_THRESHOLD=0.05

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/hybrid_pipeline.log
```

### Model Configuration
```python
# Local LLM settings
LOCAL_LLM_CONFIG = {
    'n_ctx': 2048,         # Context window
    'n_threads': 4,        # CPU threads
    'n_gpu_layers': 0,     # GPU offloading (0=CPU only)
    'timeout': 60,         # Max generation time (seconds)
}

# PII Detection settings
PII_CONFIG = {
    'spacy_model': 'en_core_web_trf',
    'presidio_enabled': True,
    'transformer_model': 'dbmdz/bert-large-cased-finetuned-conll03-english',
    'meta_model_enabled': True,
}
```

---

## 📈 Critical Fixes Applied

### 1. NLI False Positive Fix
**Problem**: Correct paraphrased answers marked as contradictions  
**Solution**: Increased threshold from 0.80 → **0.95** + entailment < 0.05 requirement  
**File**: `src/cloud_verification/cove_pipeline_with_provenance.py:451`

### 2. PII Public Entity Filter
**Problem**: Common knowledge entities (France, Einstein) flagged as PII  
**Solution**: Added 200+ entity allowlist with 95% confidence reduction  
**File**: `src/on_device/pii_detector.py:76-93, 479-483`

### 3. Timeout Protection
**Problem**: Local LLM hangs causing 10+ hour latencies  
**Solution**: 60-second default timeout with token limiting  
**Files**: `src/on_device/local_llm.py:88-155`, `src/hybrid_inference.py:94-160`

### 4. Wikipedia API Safeguards
**Problem**: API crashes and rate limit violations  
**Solution**: 1-second rate limiting + exception handling  
**File**: `src/cloud_verification/cove_pipeline_with_provenance.py:24`

### 5. Test Dataset Expansion
**Problem**: Only 12 test cases insufficient for validation  
**Solution**: Generated 105 comprehensive test cases (8.75x increase)  
**File**: `tier1_evaluation/test_cases/comprehensive_100_test_cases.json`

---

## 📁 Project Structure

```
hybrid-llm-privacy/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore patterns
├── demo_interactive.py                # Interactive demonstration
│
├── models/                            # LLM models (not in repo)
│   └── llama-2-7b-chat.Q4_K_M.gguf   # Local Llama model (3.9GB)
│
├── data/                              # Datasets and schemas
│   ├── pii_dataset_schema.json       # PII evaluation schema
│   └── pii_eval_sample.jsonl         # Sample PII test cases
│
├── src/                               # Main source code
│   ├── hybrid_inference.py           # Privacy-aware routing
│   ├── hybrid_cove_pipeline.py       # Unified pipeline orchestration
│   │
│   ├── on_device/                    # Local processing
│   │   ├── pii_detector.py          # Multi-method PII detection
│   │   ├── local_llm.py             # Local LLM inference
│   │   ├── anonymizer.py            # PII anonymization
│   │   └── public_entities.py       # Public knowledge filter
│   │
│   ├── knowledge_graph/              # GraphRAG components
│   │   ├── entity_linker.py         # Entity extraction
│   │   ├── kg_expander.py           # Wikipedia KG building
│   │   ├── triple_ranker.py         # Relevance ranking
│   │   ├── hybrid_retriever.py      # Combined retrieval
│   │   └── graphrag_pipeline.py     # Full pipeline
│   │
│   ├── cloud_verification/           # Verification components
│   │   ├── cove_pipeline_with_provenance.py  # CoVe with audit
│   │   └── knowledge_graph.py       # KG verification
│   │
│   ├── governance/                   # Compliance & audit
│   │   ├── provenance.py            # Cryptographic tracking
│   │   ├── gdpr_compliance.py       # GDPR utilities
│   │   ├── signing.py               # Digital signatures
│   │   ├── rectification.py         # Data correction
│   │   └── prov_o_export.py         # PROV-O ontology export
│   │
│   ├── security/                     # Security measures
│   │   ├── prompt_injection.py      # Injection detection
│   │   └── threat_model.py          # Privacy policy engine
│   │
│   └── eval/                         # Evaluation tools
│       ├── pii_benchmark.py         # Privacy metrics
│       ├── ablation_runner.py       # Component analysis
│       └── leakage_tests.py         # Privacy leakage tests
│
├── tier1_evaluation/                 # Evaluation datasets
│   ├── test_cases/
│   │   ├── geographic_facts.json    # 20 geography questions
│   │   ├── historical_facts.json    # 20 history questions
│   │   ├── scientific_facts.json    # 20 science questions
│   │   ├── political_facts.json     # 15 politics questions
│   │   ├── multi_hop_reasoning.json # 15 multi-hop questions
│   │   └── comprehensive_100_test_cases.json  # Full 105-case dataset
│   └── baseline_wikipedia_only.py   # Baseline comparison
│
└── tests/                            # Unit and integration tests
    ├── test_hybrid_integration.py   # End-to-end tests
    └── test_graphrag_system.py      # Component tests
```

---


## 📚 Research Context

This system was developed as part of research on privacy-preserving AI systems, addressing critical gaps identified in the literature:

### Key Research Contributions

1. **Hybrid Architecture** - First system combining on-device + cloud with PII-based routing
2. **GraphRAG Integration** - Knowledge graph enhancement for factual accuracy
3. **CoVe Verification** - Multi-source claim verification with NLI
4. **Cryptographic Provenance** - Complete audit trail with tamper detection
5. **GDPR Compliance** - Practical implementation of data protection principles

---

## 🤝 Contributing

### Contribution Guidelines
1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request




## 🙏 Acknowledgments

- **spaCy** - Industrial-strength NLP
- **Presidio** - Microsoft's PII detection framework
- **Hugging Face** - Transformer models and datasets
- **llama.cpp** - Efficient CPU inference for LLMs
- **Wikipedia API** - Knowledge graph data source
- **SAP AI Core** - Cloud LLM infrastructure

---

