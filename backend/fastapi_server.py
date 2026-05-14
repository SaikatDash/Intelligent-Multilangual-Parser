"""
FastAPI backend server for the Document Intelligence System.
Exposes the pipeline functionality through RESTful endpoints.
"""

import os
import tempfile
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure project root is importable regardless of launch directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Lazy imports to avoid dependency conflicts
pipeline = None
pipeline_error = None
database = None
genuineness_checker = None
file_validator = None
content_validator = None
qa_system = None

def get_pipeline():
    """Lazy load pipeline"""
    global pipeline, pipeline_error
    if pipeline is None:
        try:
            from pipeline.unified_extraction import UnifiedExtractionPipeline
            pipeline = UnifiedExtractionPipeline(db_path=DB_PATH)
            pipeline_error = None
        except Exception as e:
            pipeline_error = str(e)
            print(f"Warning: Could not load pipeline: {str(e)}")
    return pipeline

def get_database():
    """Lazy load database"""
    global database
    if database is None:
        try:
            from database.keyword_database import KeywordDatabase
            database = KeywordDatabase(DB_PATH)
        except Exception as e:
            print(f"Warning: Could not load database: {str(e)}")
    return database

def get_genuineness_checker():
    """Lazy load genuineness checker"""
    global genuineness_checker
    if genuineness_checker is None:
        try:
            from database.genuineness_checker import GenuinessChecker
            db = get_database()
            if db:
                genuineness_checker = GenuinessChecker(db)
        except Exception as e:
            print(f"Warning: Could not load genuineness checker: {str(e)}")
    return genuineness_checker

def get_file_validator():
    """Lazy load file validator"""
    global file_validator
    if file_validator is None:
        try:
            from doc_validators.file_validator import FileValidator
            file_validator = FileValidator()
        except Exception as e:
            print(f"Warning: Could not load file validator: {str(e)}")
    return file_validator

def get_content_validator():
    """Lazy load content validator"""
    global content_validator
    if content_validator is None:
        try:
            from doc_validators.content_validator import ContentValidator
            content_validator = ContentValidator()
        except Exception as e:
            print(f"Warning: Could not load content validator: {str(e)}")
    return content_validator

def get_qa_system():
    """Lazy load QA system"""
    global qa_system
    if qa_system is None:
        try:
            from langchain_integration.document_qa import DocumentFormatQA
            qa_system = DocumentFormatQA()
            qa_system.setup_qa_chain()
        except Exception as e:
            print(f"Warning: Could not load QA system: {str(e)}")
    return qa_system

# Initialize FastAPI app
app = FastAPI(
    title="Document Intelligence API",
    description="API for multilingual document processing, keyword extraction, and genuineness verification",
    version="1.0.0"
)

# Add CORS middleware to allow Streamlit requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
DB_PATH = "keywords.db"
UPLOAD_DIR = tempfile.gettempdir()


# Pydantic models
class KeywordCreate(BaseModel):
    keyword: str
    frequency: int = 1
    genuineness_score: float = 0.5


class KeywordUpdate(BaseModel):
    keyword: Optional[str] = None
    frequency: Optional[int] = None
    genuineness_score: Optional[float] = None


class DocumentValidation(BaseModel):
    file_path: str


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup (lazy loading)"""
    print("✓ FastAPI server initialized (lazy loading enabled)")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Document Intelligence API",
        "version": "1.0.0",
        "status": "operational"
    }


@app.get("/api/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "components": {
            "pipeline": pipeline is not None,
            "database": database is not None,
            "validators": file_validator is not None
        },
        "pipeline_error": pipeline_error
    }


# ============================================================================
# DOCUMENT PROCESSING ENDPOINTS
# ============================================================================

@app.post("/api/documents/process")
async def process_document(
    file: UploadFile = File(...),
    num_keywords: int = 20
):
    """
    Process a document and extract keywords, validate content, and check genuineness.
    
    Args:
        file: Document file to process (PDF, TXT, DOCX, etc.)
        num_keywords: Number of keywords to extract (default: 20)
    
    Returns:
        Complete analysis report with keywords, validation, and genuineness scores
    """
    temp_file_path = None
    try:
        # Get pipeline instance
        pipeline = get_pipeline()
        if not pipeline:
            detail = "Pipeline not available. Check dependencies."
            if pipeline_error:
                detail = f"{detail} ({pipeline_error})"
            raise HTTPException(status_code=503, detail=detail)
        
        # Save uploaded file temporarily
        temp_file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(temp_file_path, "wb") as buffer:
            contents = await file.read()
            buffer.write(contents)
        
        # Process document
        report = pipeline.process_document(temp_file_path, num_keywords=num_keywords)
        report['timestamp'] = datetime.now().isoformat()
        report['filename'] = file.filename
        
        return JSONResponse(content=report, status_code=200)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    finally:
        # Clean up temp file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except:
                pass


# ============================================================================
# KEYWORD MANAGEMENT ENDPOINTS
# ============================================================================

@app.get("/api/keywords")
async def list_keywords(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=1000),
    search: Optional[str] = None
):
    """
    List all keywords with optional search and pagination.
    
    Args:
        skip: Number of records to skip
        limit: Maximum number of records to return
        search: Search pattern for keywords
    
    Returns:
        List of keywords with metadata
    """
    try:
        database = get_database()
        if not database:
            return {"keywords": [], "total": 0, "skip": skip, "limit": limit}
        
        if search:
            results = database.search_keywords(search, limit=limit + skip)
            keywords = results[skip:skip + limit]
        else:
            # Get all keywords (simplified - would need pagination in DB)
            results = database.search_keywords("", limit=10000)
            keywords = results[skip:skip + limit]
        
        return {
            "keywords": keywords,
            "total": len(results),
            "skip": skip,
            "limit": limit
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/keywords/search")
async def search_keywords(
    pattern: str = Query(..., min_length=1),
    limit: int = Query(50, ge=1, le=1000)
):
    """
    Search keywords by pattern.
    
    Args:
        pattern: Search pattern
        limit: Maximum results
    
    Returns:
        Matching keywords
    """
    try:
        database = get_database()
        if not database:
            return {"pattern": pattern, "results": [], "count": 0}
        
        results = database.search_keywords(pattern, limit=limit)
        return {
            "pattern": pattern,
            "results": results,
            "count": len(results)
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/keywords")
async def create_keyword(keyword_data: KeywordCreate):
    """
    Create a new keyword in the database.
    
    Args:
        keyword_data: Keyword details
    
    Returns:
        Created keyword with ID
    """
    try:
        database = get_database()
        if not database:
            raise HTTPException(status_code=503, detail="Database not available")
        
        kw_id = database.insert_keyword(
            keyword_data.keyword,
            frequency=keyword_data.frequency,
            genuineness_score=keyword_data.genuineness_score
        )
        
        return {
            "id": kw_id,
            "keyword": keyword_data.keyword,
            "frequency": keyword_data.frequency,
            "genuineness_score": keyword_data.genuineness_score,
            "created_at": datetime.now().isoformat()
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.put("/api/keywords/{keyword_id}")
async def update_keyword(
    keyword_id: int,
    keyword_data: KeywordUpdate
):
    """
    Update an existing keyword.
    
    Args:
        keyword_id: ID of keyword to update
        keyword_data: Fields to update
    
    Returns:
        Updated keyword
    """
    try:
        database = get_database()
        if not database:
            raise HTTPException(status_code=503, detail="Database not available")
        
        # Get existing keyword
        existing = database.get_keyword_by_id(keyword_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Keyword not found")
        
        # Update fields
        keyword = keyword_data.keyword or existing['keyword']
        frequency = keyword_data.frequency if keyword_data.frequency is not None else existing['frequency']
        score = keyword_data.genuineness_score if keyword_data.genuineness_score is not None else existing['genuineness_score']
        
        # Would need to implement update method in database
        # For now, delete and recreate
        database.delete_keyword(keyword_id)
        new_id = database.insert_keyword(keyword, frequency=frequency, genuineness_score=score)
        
        return {
            "id": new_id,
            "keyword": keyword,
            "frequency": frequency,
            "genuineness_score": score,
            "updated_at": datetime.now().isoformat()
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/keywords/{keyword_id}")
async def delete_keyword(keyword_id: int):
    """
    Delete a keyword from the database.
    
    Args:
        keyword_id: ID of keyword to delete
    
    Returns:
        Confirmation message
    """
    try:
        database = get_database()
        if not database:
            raise HTTPException(status_code=503, detail="Database not available")
        
        database.delete_keyword(keyword_id)
        return {"message": f"Keyword {keyword_id} deleted successfully"}
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/keywords/stats")
async def get_keywords_stats():
    """
    Get database statistics.
    
    Returns:
        Database metrics and statistics
    """
    try:
        database = get_database()
        if not database:
            return {
                "total_keywords": 0,
                "avg_genuineness_score": 0,
                "avg_frequency": 0,
                "stats": {}
            }
        
        stats = database.get_stats()
        return {
            "total_keywords": stats.get('total_keywords', 0),
            "avg_genuineness_score": stats.get('avg_genuineness_score', 0),
            "avg_frequency": stats.get('avg_frequency', 0),
            "stats": stats
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# VALIDATION ENDPOINTS
# ============================================================================

@app.post("/api/validate/file")
async def validate_file(file: UploadFile = File(...)):
    """
    Validate a file's format and integrity.
    
    Args:
        file: File to validate
    
    Returns:
        Validation result
    """
    temp_file_path = None
    try:
        validator = get_file_validator()
        if not validator:
            raise HTTPException(status_code=503, detail="File validator not available")
        
        temp_file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(temp_file_path, "wb") as buffer:
            contents = await file.read()
            buffer.write(contents)
        
        result = validator.validate_file(temp_file_path)
        result['filename'] = file.filename
        
        return result
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except:
                pass


@app.post("/api/validate/content")
async def validate_content(text: str = Query(..., min_length=1)):
    """
    Validate content quality.
    
    Args:
        text: Text content to validate
    
    Returns:
        Validation result with health score
    """
    try:
        validator = get_content_validator()
        if not validator:
            return {"validation": {"valid": True}, "health": {"health_score": 0.5}}
        
        result = validator.validate_content(text)
        health = validator.get_content_health_score(text)
        
        return {
            "validation": result,
            "health": health
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# Q&A ENDPOINTS
# ============================================================================

@app.post("/api/qa/question")
async def ask_question(question: str = Query(..., min_length=1)):
    """
    Answer a question about document formats using LangChain Q&A.
    
    Args:
        question: Question about document formats
    
    Returns:
        Answer with relevant information
    """
    try:
        qa = get_qa_system()
        if not qa:
            return {
                "question": question,
                "answer": "Q&A system not available. Please check dependencies.",
                "source": "DocumentFormatQA"
            }
        
        answer = qa.answer_question(question)
        return {
            "question": question,
            "answer": answer.get('relevant_information', 'No answer found'),
            "source": "DocumentFormatQA"
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/qa/guidance/{doc_type}")
async def get_document_guidance(doc_type: str):
    """
    Get guidance for a specific document type.
    
    Args:
        doc_type: Document type (e.g., 'pdf', 'docx', 'txt')
    
    Returns:
        Format guidance and best practices
    """
    try:
        qa = get_qa_system()
        if not qa:
            return {
                "document_type": doc_type,
                "guidance": "Q&A system not available"
            }
        
        guidance = qa.get_document_guidance(doc_type)
        return {
            "document_type": doc_type,
            "guidance": guidance
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "detail": exc.detail,
            "timestamp": datetime.now().isoformat()
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler"""
    return JSONResponse(
        status_code=500,
        content={
            "error": True,
            "detail": "Internal server error",
            "message": str(exc),
            "timestamp": datetime.now().isoformat()
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
