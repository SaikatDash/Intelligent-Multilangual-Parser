# Unified Document Intelligence Pipeline

A comprehensive system for multilingual keyword extraction, document validation, and genuineness verification using multiple NLP models.

## 🎯 Features

### 1. **Multi-Model Keyword Extraction**
- **DSLIM**: Semantic similarity-based extraction using DistilBERT + Sentence Transformers
- **Helsinki NLP**: Named Entity Recognition (NER) with multi-lingual support
- **XLM-RoBERTa + SpaCy**: Hybrid transformer + statistical NLP approach
- **SpaCy**: Statistical NLP with POS tagging, NER, and noun chunks

### 2. **Document Validation**
- **File Format Validation**: Check file signatures, sizes, and integrity
- **Content Quality Assessment**: Validate content length, structure, and spam patterns
- **Language Consistency**: Detect encoding issues and character set problems

### 3. **Genuineness Verification**
- **Keyword Database**: Store and verify extracted keywords against known databases
- **Authenticity Scoring**: Multi-factor scoring system based on keyword patterns
- **Anomaly Detection**: Identify suspicious patterns and outliers
- **Risk Assessment**: Categorize documents as LOW, MEDIUM, HIGH, or CRITICAL risk

### 4. **LangChain Integration**
- **Q&A System**: Answer questions about document formats and validation
- **Document Guidance**: Provide recommendations for different document types
- **Format Compatibility**: Check compatibility between file formats
- **Knowledge Base**: RAG-based system with document validation rules

### 5. **Database Layer**
- **SQLite Database**: Lightweight, file-based storage
- **Keyword Management**: Insert, retrieve, search, and update keywords
- **Document Tracking**: Store document metadata and keyword associations
- **Statistics**: Get database insights and metrics

## 📦 Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Download SpaCy Model
```bash
python -m spacy download en_core_web_sm
```

## 🚀 Quick Start

### Basic Usage
```python
from pipeline.unified_extraction import UnifiedExtractionPipeline

# Initialize pipeline
pipeline = UnifiedExtractionPipeline(db_path="keywords.db")

# Process a document
report = pipeline.process_document("document.pdf", num_keywords=20)

# Access results
print(f"Keywords: {report['keywords']['extracted']}")
print(f"Genuineness: {report['genuineness']['genuineness_score']:.2%}")
print(f"Risk Level: {report['genuineness']['risk_level']}")
```

### Individual Extractor Usage
```python
from keyword_extractors import SpacyKeywordExtractor

extractor = SpacyKeywordExtractor()
keywords = extractor.extract_keywords(text, num_keywords=20)

for kw in keywords:
    print(f"{kw['keyword']}: {kw['score']:.4f}")
```

### Database Operations
```python
from database.keyword_database import KeywordDatabase

db = KeywordDatabase("keywords.db")

# Insert keyword
kw_id = db.insert_keyword("machine learning", frequency=5, genuineness_score=0.95)

# Retrieve keyword
kw_info = db.get_keyword("machine learning")

# Search keywords
results = db.search_keywords("machine", limit=10)

# Get statistics
stats = db.get_stats()
print(f"Total keywords: {stats['total_keywords']}")
```

### Genuineness Checking
```python
from database.genuineness_checker import GenuinessChecker

checker = GenuinessChecker(db)

keywords = [
    {'keyword': 'machine learning', 'score': 0.9},
    {'keyword': 'unknown_term', 'score': 0.4}
]

report = checker.generate_genuineness_report("document.pdf", keywords)
print(f"Score: {report['genuineness_score']:.2%}")
print(f"Risk: {report['risk_level']}")
```

### File Validation
```python
from validators.file_validator import FileValidator

validator = FileValidator()
result = validator.validate_file("document.pdf")

if result['valid']:
    print(f"✓ Valid {result['file_info']['extension']} file")
else:
    for error in result['errors']:
        print(f"✗ {error}")
```

### Content Validation
```python
from validators.content_validator import ContentValidator

validator = ContentValidator()
result = validator.validate_content(text)

if result['valid']:
    print("✓ Content is valid")
    health = validator.get_content_health_score(text)
    print(f"Health Score: {health['health_score']:.2f}")
```

### LangChain Q&A
```python
from langchain_integration.document_qa import DocumentFormatQA

qa_system = DocumentFormatQA()
qa_system.setup_qa_chain()

answer = qa_system.answer_question("What are best practices for PDFs?")
print(f"Answer: {answer['relevant_information']}")
```

## 📊 Architecture

```
unified_extraction_pipeline/
├── keyword_extractors/
│   ├── dslim_extractor.py          # Semantic similarity extraction
│   ├── helsinki_extractor.py        # NER-based extraction
│   ├── xlm_spacy_extractor.py       # Hybrid extraction
│   └── spacy_extractor.py           # Statistical NLP extraction
│
├── database/
│   ├── keyword_database.py          # SQLite database operations
│   └── genuineness_checker.py       # Keyword verification
│
├── validators/
│   ├── file_validator.py            # File format validation
│   └── content_validator.py         # Content quality validation
│
├── langchain_integration/
│   └── document_qa.py               # Q&A system
│
└── pipeline/
    └── unified_extraction.py        # Main orchestration
```

## 🔄 Processing Pipeline

1. **File Validation**: Check file format, size, and integrity
2. **Content Reading**: Extract text from document
3. **Content Validation**: Check content quality and language
4. **Keyword Extraction**: Run all 4 extractors in parallel
5. **Result Combination**: Merge results with weighted scoring
6. **Database Storage**: Store keywords in SQLite
7. **Genuineness Check**: Verify authenticity
8. **Q&A Guidance**: Get document format recommendations

## 📈 Scoring Systems

### Keyword Scoring (Combined)
- **Source Weight**: Number of extractors detecting keyword (0-1)
- **Extractor Score**: Individual extractor confidence (0-1)
- **Final Score**: Weighted combination

### Document Genuineness
- **Legitimate Ratio**: Percentage of known keywords
- **Unknown Ratio**: Percentage of unknown keywords
- **Anomaly Score**: Penalty for suspicious patterns
- **Final Score**: Combines all factors

### Risk Levels
- **LOW** (0.85+): Safe to process
- **MEDIUM** (0.6-0.85): Review recommended
- **HIGH** (0.4-0.6): Manual verification needed
- **CRITICAL** (<0.4): Do not trust

## 🧪 Testing

Run comprehensive tests:
```bash
python test_comprehensive.py
```

View usage examples:
```bash
python usage_examples.py
```
# Document Intelligence System - Frontend

A complete web-based frontend for the multilingual document intelligence system using **Streamlit** (UI) and **FastAPI** (backend API).

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- All core dependencies installed (see requirements_frontend.txt)
- SpaCy model downloaded

### Installation

1. **Install dependencies:**
```bash
pip install -r requirements_frontend.txt
python -m spacy download en_core_web_sm
```

2. **Start the FastAPI backend** (Terminal 1):
```bash
uvicorn backend.fastapi_server:app --host 0.0.0.0 --port 8000
```

3. **Start the Streamlit frontend** (Terminal 2):
```bash
streamlit run frontend/streamlit_app.py
```

4. **Open your browser:**
```
http://localhost:8501
```

## 📋 Architecture

### FastAPI Backend (`backend/fastapi_server.py`)

The backend exposes RESTful API endpoints wrapping the core pipeline:

#### Document Processing
- `POST /api/documents/process` - Process a document with keyword extraction
- `GET /api/documents/{id}/results` - Get processing results

#### Keyword Management
- `GET /api/keywords` - List all keywords
- `GET /api/keywords/search` - Search keywords by pattern
- `POST /api/keywords` - Add new keyword
- `PUT /api/keywords/{id}` - Update keyword
- `DELETE /api/keywords/{id}` - Delete keyword
- `GET /api/keywords/stats` - Get database statistics

#### Validation
- `POST /api/validate/file` - Validate file format/integrity
- `POST /api/validate/content` - Validate content quality

#### Q&A & Guidance
- `POST /api/qa/question` - Ask questions about document formats
- `GET /api/qa/guidance/{type}` - Get format-specific guidance

#### System
- `GET /` - Root endpoint
- `GET /api/health` - Health check

### Streamlit Frontend (`frontend/streamlit_app.py`)

Multi-page interactive web application:

#### 🏠 Home Page
- Welcome and overview
- Feature highlights
- Quick start guide

#### 📄 Document Analysis
- Upload documents (PDF, DOCX, TXT, etc.)
- Configure extraction parameters
- View results:
  - File information
  - Extracted keywords with scores
  - Genuineness analysis
  - Risk assessment
  - Document health score
- Download results as JSON or CSV

#### 🔑 Keyword Management
- **Search Keywords** - Find and delete keywords
- **Add Keyword** - Manually add new keywords to database
- **Bulk Operations** - Import/export keywords from/to CSV

#### 📊 Database & Statistics
- Database metrics and insights
- Keyword statistics
- Document health analysis

#### ⚙️ Settings & Q&A
- **Q&A Assistant** - Ask questions about document formats
- **Settings** - Configure API connection and system info

## 📁 Directory Structure

```
frontend/
├── streamlit_app.py           # Main Streamlit application
├── utils.py                   # Utility functions and APIClient class
├── .streamlit/
│   ├── config.toml           # Streamlit configuration
│   └── secrets.toml          # API configuration (local development)
└── README.md                 # This file

backend/
├── fastapi_server.py         # FastAPI backend with all endpoints
└── README.md                 # Backend documentation
```

## 🔑 Key Features

### Document Analysis
- **Multi-format support**: PDF, DOCX, TXT, XLSX, XLS
- **4 NLP models**: Semantic, NER, Hybrid, Statistical
- **Complete validation**: File format and content quality
- **Authenticity scoring**: Risk-based classification
- **Export options**: JSON or CSV download

### Keyword Management
- **Full CRUD operations**: Create, Read, Update, Delete
- **Search functionality**: Pattern-based keyword search
- **Bulk operations**: Import/export from CSV
- **Database statistics**: Metrics and insights

### Q&A System
- **Format guidance**: Get advice on document formats
- **Best practices**: Document-specific recommendations
- **Validation rules**: Understand validation criteria

## 🛠️ Configuration

### API Connection
The frontend connects to the backend via HTTP. Configure the API URL in:

1. **Streamlit Secrets** (`.streamlit/secrets.toml`):
```toml
api_url = "http://localhost:8000"
```

2. **Environment Variable**:
```bash
export STREAMLIT_API_URL="http://localhost:8000"
```

### Streamlit Configuration
Edit `.streamlit/config.toml` to customize:
- Theme colors and styling
- Server port (default: 8501)
- Upload size limits
- Logger level

## 📊 API Response Examples

### Document Processing
```json
{
  "success": true,
  "filename": "document.pdf",
  "file_info": {
    "name": "document.pdf",
    "extension": "pdf",
    "size_mb": 2.5
  },
  "keywords": {
    "extracted": [
      {
        "keyword": "machine learning",
        "sources": ["dslim", "spacy"],
        "combined_score": 0.92
      }
    ],
    "total_count": 20
  },
  "genuineness": {
    "genuineness_score": 0.87,
    "risk_level": "LOW",
    "recommendation": "✓ Document appears genuine"
  },
  "document_health": {
    "health_score": 0.85,
    "is_healthy": true
  }
}
```

### Keywords Search
```json
{
  "pattern": "machine",
  "results": [
    {
      "id": 1,
      "keyword": "machine learning",
      "frequency": 5,
      "genuineness_score": 0.95
    }
  ],
  "count": 1
}
```

### Database Statistics
```json
{
  "total_keywords": 150,
  "avg_genuineness_score": 0.82,
  "avg_frequency": 2.3
}
```

## 🧪 Testing

### Test the API
```bash
# Health check
curl http://localhost:8000/api/health

# List keywords
curl http://localhost:8000/api/keywords?limit=10

# Search keywords
curl "http://localhost:8000/api/keywords/search?pattern=test"
```

### Test the Frontend
Simply navigate through the Streamlit interface in your browser.

## 🐛 Troubleshooting

### "API Disconnected" Error
1. Check that FastAPI is running: `uvicorn backend.fastapi_server:app --port 8000`
2. Verify the API URL in `.streamlit/secrets.toml`
3. Check firewall settings for port 8000

### File Upload Issues
- Check `maxUploadSize` in `.streamlit/config.toml` (default: 500MB)
- Supported formats: PDF, DOCX, DOC, XLSX, XLS, TXT

### Slow Processing
- Large files may take time due to model loading
- Use smaller documents for testing
- Consider using SpaCy-only extraction for faster processing

### Memory Issues
- Reduce number of keywords to extract
- Process documents in smaller batches
- Increase available system RAM

## 📚 Documentation

- **README.md** - Complete project documentation
- **QUICKSTART.md** - 5-minute setup guide
- **usage_examples.py** - Code examples

## 🤝 Integration with Core System

The frontend seamlessly integrates with the core pipeline:

1. **Document Upload** → FastAPI backend
2. **FastAPI** → Core pipeline modules
3. **Results** → Streamlit UI → User
4. **Database** → Persistent keyword storage

All existing functionality is preserved and exposed through the web interface.

## 📈 Features Implemented

✅ Multi-page Streamlit application
✅ FastAPI backend with CORS
✅ RESTful API endpoints
✅ File upload and processing
✅ Keyword management (CRUD)
✅ Database statistics
✅ Q&A guidance system
✅ Risk assessment visualization
✅ Download functionality
✅ Session state management
✅ Error handling and validation
✅ Responsive UI with custom CSS

## 🔐 Security Considerations

- CORS enabled for development (restrict in production)
- File upload size limits enforced
- Input validation on all endpoints
- Temporary file cleanup
- Error details suppressed for production

### UnifiedExtractionPipeline
```python
class UnifiedExtractionPipeline:
    def process_document(file_path, num_keywords=20) -> Dict
    def _validate_file(file_path) -> Dict
    def _extract_keywords(text, num_keywords) -> Dict
    def _check_genuineness(keywords) -> Dict
```

### KeywordDatabase
```python
class KeywordDatabase:
    def insert_keyword(keyword, frequency, genuineness_score) -> int
    def get_keyword(keyword) -> Dict
    def search_keywords(pattern, limit) -> List[Dict]
    def get_stats() -> Dict
```

### GenuinessChecker
```python
class GenuinessChecker:
    def check_keyword_legitimacy(keyword) -> Dict
    def check_document_keywords(keywords) -> Dict
    def generate_genuineness_report(document_name, keywords) -> Dict
```

### FileValidator
```python
class FileValidator:
    def validate_file(file_path) -> Dict
    def get_file_hash(file_path, algorithm) -> str
    def get_file_statistics(file_path) -> Dict
```

### ContentValidator
```python
class ContentValidator:
    def validate_content(text) -> Dict
    def check_content_diversity(text) -> Dict
    def get_content_health_score(text) -> Dict
```

### DocumentFormatQA
```python
class DocumentFormatQA:
    def answer_question(question) -> Dict
    def validate_document_format(file_path) -> Dict
    def get_document_guidance(document_type) -> Dict
```

## 🎨 Output Examples

### Complete Report
```python
{
    'success': True,
    'file_info': {
        'name': 'document.pdf',
        'extension': 'pdf',
        'size_mb': 1.25
    },
    'keywords': {
        'extracted': [
            {
                'keyword': 'machine learning',
                'sources': ['dslim', 'spacy'],
                'combined_score': 0.92
            },
            ...
        ],
        'total_count': 20
    },
    'genuineness': {
        'genuineness_score': 0.85,
        'risk_level': 'LOW',
        'recommendation': '✓ Document appears genuine'
    }
}
```

## 🔧 Configuration

### Database Settings
```python
pipeline = UnifiedExtractionPipeline(db_path="custom_keywords.db")
```

### Extractor Options
```python
extractor = DSLIMKeywordExtractor(model_name="all-MiniLM-L6-v2")
extractor = SpacyKeywordExtractor(model_name="en_core_web_md")
```

### Validation Thresholds
```python
validator = FileValidator()
validator.MAX_FILE_SIZE = 200 * 1024 * 1024  # 200MB
validator = ContentValidator()
validator.min_content_length = 500
```

## 📚 Documentation

- See `usage_examples.py` for detailed examples
- See `test_comprehensive.py` for test patterns
- See individual module docstrings for API details

## 🐛 Troubleshooting

### SpaCy Model Not Found
```bash
python -m spacy download en_core_web_sm
```

### Memory Issues with Large Documents
- Use sampling or chunking
- Reduce `num_keywords` parameter
- Process in batches

### Slow Extraction
- DSLIM and XLM models are slower on CPU
- Consider using GPU with CUDA
- Use SpaCy-only for fast processing

## 📄 License

This project is provided as-is for research and educational purposes.

