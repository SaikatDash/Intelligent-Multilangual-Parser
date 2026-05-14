from typing import List, Dict


class DocumentFormatQA:
    """Q&A system for document format questions"""
    
    def __init__(self):
        """Initialize LangChain Q&A system"""
        self.embeddings = None
        self.vector_store = None
        self.qa_chain = None
        self.documents_loaded = False
        self.knowledge_texts = []
        self.prompt_template = None
        
        print("✓ LangChain Q&A system initialized\n")
    
    def load_document_knowledge(self, documents: List[Dict]):
        """Load document examples and rules into knowledge base"""
        print("Loading document knowledge base...")
        
        # Create knowledge base text
        knowledge_texts = self._create_knowledge_base(documents)
        
        self.knowledge_texts = knowledge_texts

        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter
            from langchain_community.vectorstores import FAISS
            from langchain_community.embeddings import HuggingFaceEmbeddings

            self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100,
                separators=["\n\n", "\n", " ", ""]
            )

            chunks = []
            for text in knowledge_texts:
                split_chunks = text_splitter.split_text(text)
                chunks.extend(split_chunks)

            print(f"   Created {len(chunks)} knowledge chunks")

            self.vector_store = FAISS.from_texts(chunks, self.embeddings)
        except Exception as e:
            print(f"   ⚠ LangChain knowledge base unavailable: {e}")
            self.vector_store = None

        self.documents_loaded = True
        print("✓ Document knowledge base loaded\n")
    
    def _create_knowledge_base(self, documents: List[Dict]) -> List[str]:
        """Create knowledge base from document information"""
        knowledge_base = []
        
        # Add document format information
        format_info = """
        # Document Format Guide
        
        ## Supported Formats:
        1. PDF - Portable Document Format
           - Best for preserving layout
           - Supports images, fonts, colors
           - Universal compatibility
        
        2. DOCX - Microsoft Word Format
           - Editable text format
           - Supports tables, images, formatting
           - Wide compatibility
        
        3. TXT - Plain Text
           - Simple text format
           - No formatting
           - Universal compatibility
        
        4. Images (JPG, PNG, GIF)
           - Scanned documents
           - Screenshots
           - Photos of documents
        
        ## Validation Rules:
        - File size limits typically 100MB
        - Must have valid magic bytes
        - Content must match file extension
        - Encoding must be valid (UTF-8 recommended)
        """
        knowledge_base.append(format_info)
        
        # Add validation guidelines
        validation_guide = """
        # Document Validation Guidelines
        
        ## Content Validation:
        1. Check for minimum content length (typically 100 characters)
        2. Verify language consistency
        3. Check for suspicious patterns
        4. Validate keyword authenticity
        
        ## File Validation:
        1. Verify file signature/magic bytes
        2. Check file encoding
        3. Validate file size
        4. Confirm extension matches actual format
        
        ## Metadata Validation:
        1. Check document creation date
        2. Verify last modified date
        3. Check author information
        4. Validate document properties
        
        ## Genuineness Checks:
        1. Compare keywords with known databases
        2. Check for spam/fake keywords
        3. Verify keyword frequency patterns
        4. Check for anomalies in content
        """
        knowledge_base.append(validation_guide)
        
        # Add document examples
        if documents:
            examples = "# Document Examples\n\n"
            for i, doc in enumerate(documents, 1):
                examples += f"## Document {i}\n"
                examples += f"Format: {doc.get('format', 'Unknown')}\n"
                examples += f"Keywords: {', '.join(doc.get('keywords', [])[:5])}\n"
                examples += f"Genuineness: {doc.get('genuineness_score', 'N/A')}\n\n"
            knowledge_base.append(examples)
        
        return knowledge_base
    
    def setup_qa_chain(self):
        """Setup the QA chain"""
        if not self.vector_store:
            print("⚠ Knowledge base not loaded. Loading default knowledge base...")
            self.load_document_knowledge([])

        if not self.vector_store:
            print("⚠ Falling back to text-only QA mode\n")
            self.qa_chain = "fallback"
            return
        
        print("Setting up QA chain...")
        
        # Create retriever
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        
        # Create prompt
        from langchain.prompts import PromptTemplate

        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a document validation expert. Answer questions about document formats, 
            validation rules, and genuineness checking based on the provided context.
            
            Context: {context}
            
            Question: {question}
            
            Answer: """
        )
        
        # Simple QA without LLM (use retrieval only)
        self.qa_chain = retriever
        self.prompt_template = prompt_template
        
        print("✓ QA chain ready\n")
    
    def answer_question(self, question: str, top_k: int = 3) -> Dict:
        """Answer a question about documents"""
        if not self.qa_chain:
            self.setup_qa_chain()
        
        try:
            if self.vector_store and hasattr(self.qa_chain, "get_relevant_documents"):
                results = self.qa_chain.get_relevant_documents(question)
                relevant_information = [doc.page_content for doc in results[:top_k]]
                confidence = 'HIGH' if results else 'LOW'
                sources = len(results)
            else:
                relevant_information = self._fallback_retrieve(question, top_k)
                confidence = 'MEDIUM' if relevant_information else 'LOW'
                sources = len(relevant_information)
            
            answer = {
                'question': question,
                'relevant_information': relevant_information,
                'confidence': confidence,
                'sources': sources
            }
            
            return answer
        
        except Exception as e:
            return {
                'question': question,
                'error': str(e),
                'relevant_information': [],
                'confidence': 'LOW'
            }

    def _fallback_retrieve(self, question: str, top_k: int = 3) -> List[str]:
        """Return matching knowledge snippets when LangChain is unavailable."""
        if not self.knowledge_texts:
            return []

        question_terms = {
            term.lower().strip('.,?!:;()[]{}')
            for term in question.split()
            if len(term) > 3
        }

        scored = []
        for text in self.knowledge_texts:
            lowered = text.lower()
            score = sum(1 for term in question_terms if term in lowered)
            if score:
                scored.append((score, text))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [text for _, text in scored[:top_k]]
    
    def validate_document_format(self, file_path: str) -> Dict:
        """Validate document format using knowledge base"""
        import os
        
        if not os.path.exists(file_path):
            return {
                'valid': False,
                'reason': 'File not found',
                'format': 'Unknown'
            }
        
        # Get file extension
        _, ext = os.path.splitext(file_path)
        ext = ext.lower().strip('.')
        
        # Get file size
        file_size = os.path.getsize(file_path)
        
        # Ask validation question
        question = f"Is {ext} a valid document format? What are the validation rules for {ext} files?"
        
        validation_info = self.answer_question(question)
        
        return {
            'file_path': file_path,
            'format': ext,
            'file_size_mb': file_size / (1024 * 1024),
            'validation_info': validation_info,
            'is_valid_size': file_size < 100 * 1024 * 1024,  # 100MB limit
            'recommendation': validation_info['relevant_information'][0] if validation_info['relevant_information'] else 'No validation info available'
        }
    
    def get_document_guidance(self, document_type: str) -> Dict:
        """Get guidance for specific document types"""
        question = f"What are the best practices for {document_type} documents? How should they be formatted and validated?"
        
        guidance = self.answer_question(question)
        
        return {
            'document_type': document_type,
            'guidance': guidance,
            'recommendations': guidance['relevant_information']
        }
    
    def check_format_compatibility(self, file_format1: str, file_format2: str) -> Dict:
        """Check compatibility between two file formats"""
        question = f"Are {file_format1} and {file_format2} formats compatible? Can {file_format1} be converted to {file_format2}?"
        
        compatibility_info = self.answer_question(question)
        
        return {
            'format_1': file_format1,
            'format_2': file_format2,
            'compatibility': compatibility_info,
            'conversion_possible': 'convert' in compatibility_info.get('relevant_information', [])
        }
