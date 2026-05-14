"""
Unified Extraction Pipeline - Complete document processing workflow
"""

import os
import hashlib
from pathlib import Path
import importlib
from typing import List, Dict
import pdfplumber
from database.keyword_database import KeywordDatabase
from database.genuineness_checker import GenuinessChecker
from langchain_integration.document_qa import DocumentFormatQA
from doc_validators.file_validator import FileValidator
from doc_validators.content_validator import ContentValidator


class UnifiedExtractionPipeline:
    """Complete pipeline for document processing and validation"""
    
    def __init__(self, db_path: str = "keywords.db"):
        """Initialize unified pipeline"""
        print("=" * 70)
        print("🚀 INITIALIZING UNIFIED EXTRACTION PIPELINE")
        print("=" * 70 + "\n")
        
        # Initialize components
        print("1️⃣ Loading Keyword Extractors...\n")
        self.extractors = {}
        self.extractor_specs = {}
        self._initialize_extractors()
        
        print("\n2️⃣ Initializing Database...\n")
        self.db = KeywordDatabase(db_path)
        self.genuineness_checker = GenuinessChecker(self.db)
        
        print("\n3️⃣ Setting up Validators...\n")
        self.file_validator = FileValidator()
        self.content_validator = ContentValidator()
        
        print("\n4️⃣ Loading LangChain Q&A...\n")
        self.document_qa = DocumentFormatQA()
        
        print("\n✓ Pipeline initialized and ready!\n")
        print("=" * 70 + "\n")
    
    def _initialize_extractors(self):
        """Register all keyword extractors for lazy loading"""
        self.extractor_specs = {
            'dslim': ('keyword_extractors.dslim_extractor', 'DSLIMKeywordExtractor'),
            'helsinki': ('keyword_extractors.helsinki_extractor', 'HelsinkiKeywordExtractor'),
            'xlm_spacy': ('keyword_extractors.xlm_spacy_extractor', 'XLMSpacyKeywordExtractor'),
            'spacy': ('keyword_extractors.spacy_extractor', 'SpacyKeywordExtractor'),
        }

        for name in self.extractor_specs:
            self.extractors[name] = None

    def _load_extractor(self, name: str):
        """Load a keyword extractor on demand."""
        if self.extractors.get(name) is not None:
            return self.extractors[name]

        module_path, class_name = self.extractor_specs[name]

        try:
            print(f"   Loading {name.replace('_', ' ').title()} extractor...")
            module = importlib.import_module(module_path)
            extractor_class = getattr(module, class_name)
            self.extractors[name] = extractor_class()
        except Exception as e:
            print(f"   ⚠ {name} load failed: {e}")
            self.extractors[name] = None

        return self.extractors[name]
    
    def process_document(self, file_path: str, num_keywords: int = 20) -> Dict:
        """Process document through complete pipeline"""
        print("\n" + "=" * 70)
        print("📄 PROCESSING DOCUMENT")
        print("=" * 70 + "\n")
        
        # Step 1: Validate File
        print("Step 1️⃣: Validating File...")
        file_validation = self._validate_file(file_path)
        
        if not file_validation['valid']:
            print(f"❌ File validation failed: {file_validation['errors']}")
            return {
                'success': False,
                'error': 'File validation failed',
                'details': file_validation
            }
        
        print("✓ File validation passed\n")
        
        # Step 2: Read Content
        print("Step 2️⃣: Reading Document Content...")
        text = self._read_file_content(file_path)
        
        if not text:
            return {
                'success': False,
                'error': 'Could not read document content'
            }
        
        print(f"✓ Read {len(text)} characters\n")
        
        # Step 3: Validate Content
        print("Step 3️⃣: Validating Content...")
        content_validation = self._validate_content(text)
        
        if not content_validation['valid']:
            print(f"⚠ Content has issues: {content_validation['errors']}")
        else:
            print("✓ Content validation passed")
        
        print()
        
        # Step 4: Extract Keywords
        print("Step 4️⃣: Extracting Keywords (Multi-Model)...")
        extracted_keywords = self._extract_keywords(text, num_keywords)
        
        print(f"✓ Extracted keywords from {len([k for k in extracted_keywords.values() if k])} models\n")
        
        # Step 5: Combine Results
        print("Step 5️⃣: Combining Results...")
        combined_keywords = self._combine_extraction_results(extracted_keywords, num_keywords)
        
        print(f"✓ Combined into {len(combined_keywords)} unique keywords\n")
        
        # Step 6: Store in Database
        print("Step 6️⃣: Storing Keywords...")
        self._store_keywords(combined_keywords)
        print("✓ Keywords stored\n")
        
        # Step 7: Check Genuineness
        print("Step 7️⃣: Checking Document Genuineness...")
        genuineness_report = self._check_genuineness(combined_keywords)
        
        print(f"✓ Genuineness: {genuineness_report['genuineness_score']:.2%}\n")
        
        # Step 8: Get Document Guidance
        print("Step 8️⃣: Getting Document Guidance...")
        guidance = self.document_qa.validate_document_format(file_path)
        print("✓ Guidance retrieved\n")
        
        # Final Report
        report = {
            'success': True,
            'file_path': file_path,
            'file_info': file_validation['file_info'],
            'content_metrics': content_validation['metrics'],
            'keywords': {
                'extracted': combined_keywords,
                'total_count': len(combined_keywords),
                'by_extractor': {
                    name: len(keywords) if keywords else 0
                    for name, keywords in extracted_keywords.items()
                }
            },
            'genuineness': genuineness_report,
            'guidance': guidance,
            'document_health': self.content_validator.get_content_health_score(text)
        }
        
        self._print_report(report)
        
        return report
    
    def _validate_file(self, file_path: str) -> Dict:
        """Validate file"""
        return self.file_validator.validate_file(file_path)
    
    def _read_file_content(self, file_path: str) -> str:
        """Read file content"""
        try:
            suffix = Path(file_path).suffix.lower()

            if suffix == '.pdf':
                extracted_pages = []
                with pdfplumber.open(file_path) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text() or ''
                        if page_text:
                            extracted_pages.append(page_text)

                return '\n\n'.join(extracted_pages)

            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception as e:
            print(f"Error reading file: {e}")
            return ""
    
    def _validate_content(self, text: str) -> Dict:
        """Validate content"""
        return self.content_validator.validate_content(text)
    
    def _extract_keywords(self, text: str, num_keywords: int) -> Dict:
        """Extract keywords using all available extractors"""
        results = {}
        
        for name in self.extractor_specs:
            extractor = self._load_extractor(name)
            if extractor is None:
                results[name] = None
                continue
            
            try:
                print(f"   Extracting with {name}...")
                keywords = extractor.extract_keywords(text, num_keywords)
                results[name] = keywords
            except Exception as e:
                print(f"   ⚠ {name} extraction failed: {e}")
                results[name] = None
        
        return results
    
    def _combine_extraction_results(self, extraction_results: Dict, num_keywords: int) -> List[Dict]:
        """Combine results from multiple extractors"""
        combined = {}
        
        for extractor_name, keywords in extraction_results.items():
            if not keywords:
                continue
            
            for kw in keywords:
                kw_text = kw.get('keyword', '')
                kw_lower = kw_text.lower()
                
                if kw_lower not in combined:
                    combined[kw_lower] = {
                        'keyword': kw_text,
                        'sources': [],
                        'scores': []
                    }
                
                # Record source and score
                score = kw.get('score') or kw.get('combined_score') or kw.get('xlm_score') or 0.5
                combined[kw_lower]['sources'].append(extractor_name)
                combined[kw_lower]['scores'].append(score)
        
        # Calculate combined scores
        final_keywords = []
        for kw_lower, data in combined.items():
            avg_score = sum(data['scores']) / len(data['scores']) if data['scores'] else 0.5
            
            final_keywords.append({
                'keyword': data['keyword'],
                'sources': data['sources'],
                'source_count': len(data['sources']),
                'average_score': avg_score,
                'combined_score': min((len(data['sources']) / 4) * 0.3 + avg_score * 0.7, 1.0)
            })
        
        # Sort by score
        final_keywords.sort(key=lambda x: x['combined_score'], reverse=True)
        
        return final_keywords[:num_keywords]
    
    def _store_keywords(self, keywords: List[Dict]):
        """Store keywords in database"""
        count = 0
        for kw in keywords:
            try:
                keyword_id = self.db.insert_keyword(
                    keyword=kw['keyword'],
                    frequency=1,
                    genuineness_score=0.5
                )
                count += 1
            except Exception as e:
                print(f"Error storing keyword: {e}")
        
        print(f"   Stored {count} keywords")
    
    def _check_genuineness(self, keywords: List[Dict]) -> Dict:
        """Check document genuineness"""
        return self.genuineness_checker.generate_genuineness_report(
            "Processed Document",
            keywords
        )
    
    def _print_report(self, report: Dict):
        """Print processing report"""
        print("=" * 70)
        print("📊 PROCESSING REPORT")
        print("=" * 70 + "\n")
        
        print(f"File: {report['file_path']}")
        print(f"Format: {report['file_info']['extension']}")
        print(f"Size: {report['file_info']['size_mb']:.2f} MB\n")
        
        print(f"Keywords Found: {report['keywords']['total_count']}")
        print(f"By Extractor:")
        for ext, count in report['keywords']['by_extractor'].items():
            print(f"  • {ext}: {count}")
        
        print(f"\nGenuineness Score: {report['genuineness']['genuineness_score']:.2%}")
        print(f"Risk Level: {report['genuineness']['risk_level']}\n")
        
        print("Top Keywords:")
        for i, kw in enumerate(report['keywords']['extracted'][:10], 1):
            print(f"  {i}. {kw['keyword']:<25} (Score: {kw.get('combined_score', 0):.4f})")
        
        print("\n" + "=" * 70 + "\n")
