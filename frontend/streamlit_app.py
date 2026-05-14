"""
Streamlit Frontend for Document Intelligence System
Multi-page application for document processing, keyword management, and analysis
"""

import streamlit as st
import requests
import json
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Document Intelligence System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding-top: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
API_BASE_URL = st.secrets.get("api_url", "http://localhost:8000")

# Initialize session state
if "api_connected" not in st.session_state:
    st.session_state.api_connected = False
    st.session_state.documents = []
    st.session_state.current_document = None


def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/api/health", timeout=5)
        return response.status_code == 200
    except:
        return False


def process_document(file, num_keywords: int = 20):
    """Process document via API"""
    try:
        files = {"file": (file.name, file, file.type)}
        params = {"num_keywords": num_keywords}
        
        response = requests.post(
            f"{API_BASE_URL}/api/documents/process",
            files=files,
            params=params,
            timeout=300
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            return None
    
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Make sure the backend is running on " + API_BASE_URL)
        return None
    except Exception as e:
        st.error(f"Error processing document: {str(e)}")
        return None


def display_risk_badge(risk_level: str):
    """Display risk level as a colored badge"""
    colors = {
        "LOW": "green",
        "MEDIUM": "orange",
        "HIGH": "red",
        "CRITICAL": "darkred"
    }
    color = colors.get(risk_level, "gray")
    return f'<span style="background-color: {color}; color: white; padding: 0.25rem 0.75rem; border-radius: 0.25rem; font-weight: bold;">{risk_level}</span>'


def display_home():
    """Home/Dashboard page"""
    st.title("📄 Document Intelligence System")
    
    # Check API connection
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if check_api_health():
            st.success("✅ API Connected")
            st.session_state.api_connected = True
        else:
            st.error("❌ API Disconnected")
            st.session_state.api_connected = False
            st.info(f"Make sure the backend is running: `uvicorn backend.fastapi_server:app --port 8000`")
            return
    
    with col2:
        st.metric("Total Processed", "0", "documents")
    
    with col3:
        st.metric("Database Keywords", "0", "entries")
    
    st.divider()
    
    # Introduction
    st.markdown("""
    ### 🎯 Welcome to Document Intelligence System
    
    This platform provides comprehensive document analysis and keyword extraction using multiple AI models:
    
    - **🔤 Keyword Extraction**: 4 advanced NLP models for robust keyword identification
    - **✅ Document Validation**: File format and content quality verification
    - **🔒 Genuineness Check**: Authenticity scoring and risk assessment
    - **📊 Database Management**: Manage your keyword database
    - **❓ Q&A Guidance**: Get format recommendations via AI
    
    ### 🚀 Quick Start
    
    1. Navigate to **Document Analysis** to upload and process documents
    2. View extracted keywords and genuineness scores
    3. Manage keywords in **Keyword Management**
    4. Check statistics in **Database & Statistics**
    """)
    
    # Feature highlights
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        #### 🔤 Multi-Model Extraction
        - DSLIM (Semantic)
        - Helsinki (NER)
        - XLM-SpaCy (Hybrid)
        - SpaCy (Fast)
        """)
    
    with col2:
        st.markdown("""
        #### 🔒 Genuineness Verification
        - Authenticity scoring
        - Anomaly detection
        - Risk assessment
        - Pattern analysis
        """)
    
    with col3:
        st.markdown("""
        #### 📊 Data Management
        - Keyword database
        - Statistics
        - Visualizations
        - Batch operations
        """)


def display_document_analysis():
    """Document Analysis page"""
    st.title("📄 Document Analysis")
    
    if not st.session_state.api_connected:
        st.error("❌ API is not connected. Please check the home page.")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload a document (PDF, TXT, DOCX, etc.)",
            type=["pdf", "txt", "docx", "doc", "xlsx", "xls"]
        )
    
    with col2:
        num_keywords = st.number_input(
            "Number of keywords to extract",
            min_value=5,
            max_value=100,
            value=20
        )
    
    if uploaded_file is not None:
        st.divider()
        
        with st.spinner("Processing document..."):
            result = process_document(uploaded_file, num_keywords)
        
        if result:
            # Store in session
            st.session_state.current_document = result
            
            # File information
            st.subheader("📋 File Information")
            if_col1, if_col2, if_col3 = st.columns(3)
            
            with if_col1:
                st.metric("Filename", result.get("filename", "N/A"))
            with if_col2:
                if "file_info" in result:
                    st.metric("Extension", result["file_info"].get("extension", "N/A"))
            with if_col3:
                if "file_info" in result:
                    st.metric("File Size (MB)", f"{result['file_info'].get('size_mb', 0):.2f}")
            
            st.divider()
            
            # Genuineness Section
            if "genuineness" in result:
                gen = result["genuineness"]
                st.subheader("🔒 Genuineness Analysis")
                
                gen_col1, gen_col2, gen_col3 = st.columns(3)
                
                with gen_col1:
                    score = gen.get("genuineness_score", 0)
                    st.metric("Genuineness Score", f"{score:.2%}")
                
                with gen_col2:
                    risk = gen.get("risk_level", "UNKNOWN")
                    st.markdown("Risk Level:")
                    st.markdown(display_risk_badge(risk), unsafe_allow_html=True)
                
                with gen_col3:
                    legitimate = gen.get("legitimate_ratio", 0)
                    st.metric("Legitimate Ratio", f"{legitimate:.2%}")
                
                recommendation = gen.get("recommendation", "")
                if recommendation:
                    if "genuine" in recommendation.lower() or "safe" in recommendation.lower():
                        st.markdown(f'<div class="success-box">{recommendation}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="warning-box">{recommendation}</div>', unsafe_allow_html=True)
            
            st.divider()
            
            # Keywords Section
            if "keywords" in result and "extracted" in result["keywords"]:
                st.subheader("🔑 Extracted Keywords")
                
                keywords = result["keywords"]["extracted"]
                if keywords:
                    # Create dataframe
                    df = pd.DataFrame(keywords)
                    
                    # Display as table
                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "keyword": st.column_config.TextColumn("Keyword"),
                            "sources": st.column_config.TextColumn("Extraction Methods"),
                            "combined_score": st.column_config.ProgressColumn(
                                "Confidence Score",
                                min_value=0,
                                max_value=1,
                                format="%.2f"
                            )
                        }
                    )
                    
                    # Keyword visualization
                    fig = px.bar(
                        df.sort_values("combined_score", ascending=True).tail(15),
                        x="combined_score",
                        y="keyword",
                        orientation="h",
                        title="Top 15 Keywords by Confidence Score",
                        labels={"combined_score": "Confidence Score", "keyword": "Keyword"},
                        color="combined_score",
                        color_continuous_scale="Viridis"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No keywords extracted")
            
            st.divider()
            
            # Document Health
            if "document_health" in result:
                health = result["document_health"]
                st.subheader("💪 Document Health")
                
                health_col1, health_col2 = st.columns(2)
                with health_col1:
                    st.metric("Health Score", f"{health.get('health_score', 0):.2%}")
                with health_col2:
                    status = "✅ Healthy" if health.get('is_healthy') else "⚠️ Issues Found"
                    st.metric("Status", status)
            
            st.divider()
            
            # Download results
            st.subheader("📥 Export Results")
            col1, col2 = st.columns(2)
            
            with col1:
                json_str = json.dumps(result, indent=2)
                st.download_button(
                    label="📥 Download as JSON",
                    data=json_str,
                    file_name=f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
            
            with col2:
                if "keywords" in result and "extracted" in result["keywords"]:
                    df = pd.DataFrame(result["keywords"]["extracted"])
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Keywords as CSV",
                        data=csv,
                        file_name=f"keywords_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )


def display_keyword_management():
    """Keyword Management page"""
    st.title("🔑 Keyword Management")
    
    if not st.session_state.api_connected:
        st.error("❌ API is not connected. Please check the home page.")
        return
    
    tab1, tab2, tab3 = st.tabs(["Search Keywords", "Add Keyword", "Bulk Operations"])
    
    with tab1:
        st.subheader("🔍 Search Keywords")
        search_query = st.text_input("Search keywords", placeholder="Enter keyword or pattern")
        
        if search_query:
            with st.spinner("Searching..."):
                try:
                    response = requests.get(
                        f"{API_BASE_URL}/api/keywords/search",
                        params={"pattern": search_query, "limit": 50}
                    )
                    
                    if response.status_code == 200:
                        results = response.json()
                        
                        st.success(f"Found {results['count']} results")
                        
                        if results['results']:
                            df = pd.DataFrame(results['results'])
                            
                            # Display table
                            st.dataframe(
                                df,
                                use_container_width=True,
                                hide_index=True
                            )
                            
                            # Delete option
                            st.subheader("Delete Keyword")
                            if 'id' in df.columns:
                                selected_id = st.selectbox(
                                    "Select keyword to delete",
                                    options=df['id'].tolist(),
                                    format_func=lambda x: f"{df[df['id'] == x]['keyword'].values[0]} (ID: {x})"
                                )
                                
                                if st.button("Delete Selected Keyword"):
                                    del_response = requests.delete(
                                        f"{API_BASE_URL}/api/keywords/{selected_id}"
                                    )
                                    if del_response.status_code == 200:
                                        st.success("✅ Keyword deleted successfully")
                                        st.rerun()
                    else:
                        st.error(f"Error: {response.json()}")
                
                except Exception as e:
                    st.error(f"Error searching keywords: {str(e)}")
    
    with tab2:
        st.subheader("➕ Add New Keyword")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            keyword = st.text_input("Keyword", placeholder="Enter keyword")
        with col2:
            frequency = st.number_input("Frequency", min_value=1, value=1)
        with col3:
            score = st.slider("Genuineness Score", 0.0, 1.0, 0.5)
        
        if st.button("Add Keyword"):
            if keyword:
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/api/keywords",
                        json={
                            "keyword": keyword,
                            "frequency": frequency,
                            "genuineness_score": score
                        }
                    )
                    
                    if response.status_code == 200:
                        st.success(f"✅ Keyword '{keyword}' added successfully!")
                        st.rerun()
                    else:
                        st.error(f"Error: {response.json()}")
                
                except Exception as e:
                    st.error(f"Error adding keyword: {str(e)}")
            else:
                st.warning("Please enter a keyword")
    
    with tab3:
        st.subheader("📊 Bulk Operations")
        
        operation = st.radio(
            "Select operation",
            ["Import Keywords from CSV", "Export All Keywords"]
        )
        
        if operation == "Export All Keywords":
            if st.button("Export All Keywords"):
                try:
                    response = requests.get(
                        f"{API_BASE_URL}/api/keywords",
                        params={"limit": 10000}
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        df = pd.DataFrame(data['keywords'])
                        
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download CSV",
                            data=csv,
                            file_name=f"keywords_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                except Exception as e:
                    st.error(f"Error exporting keywords: {str(e)}")
        
        else:  # Import
            uploaded_csv = st.file_uploader("Upload CSV file", type=["csv"])
            if uploaded_csv:
                try:
                    df = pd.read_csv(uploaded_csv)
                    st.dataframe(df, use_container_width=True)
                    
                    if st.button("Import Keywords"):
                        success_count = 0
                        for idx, row in df.iterrows():
                            try:
                                requests.post(
                                    f"{API_BASE_URL}/api/keywords",
                                    json={
                                        "keyword": str(row.get('keyword', '')),
                                        "frequency": int(row.get('frequency', 1)),
                                        "genuineness_score": float(row.get('genuineness_score', 0.5))
                                    }
                                )
                                success_count += 1
                            except:
                                pass
                        
                        st.success(f"✅ Imported {success_count} keywords")
                        st.rerun()
                
                except Exception as e:
                    st.error(f"Error importing keywords: {str(e)}")


def display_statistics():
    """Database & Statistics page"""
    st.title("📊 Database & Statistics")
    
    if not st.session_state.api_connected:
        st.error("❌ API is not connected. Please check the home page.")
        return
    
    try:
        response = requests.get(f"{API_BASE_URL}/api/keywords/stats")
        
        if response.status_code == 200:
            stats = response.json()
            
            # Key metrics
            st.subheader("📈 Database Metrics")
            
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            with metric_col1:
                st.metric(
                    "Total Keywords",
                    stats.get('total_keywords', 0)
                )
            
            with metric_col2:
                st.metric(
                    "Avg Genuineness Score",
                    f"{stats.get('avg_genuineness_score', 0):.2%}"
                )
            
            with metric_col3:
                st.metric(
                    "Avg Frequency",
                    f"{stats.get('avg_frequency', 0):.2f}"
                )
            
            with metric_col4:
                st.metric(
                    "Last Updated",
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                )
            
            st.divider()
            
            # Sample visualization (would need actual data)
            st.subheader("📊 Key Insights")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.info("""
                #### 🔐 Quality Assurance
                - Keywords tracked by genuineness score
                - Risk-based categorization
                - Anomaly detection enabled
                """)
            
            with col2:
                st.info("""
                #### 📚 Content Analysis
                - Document validation metrics
                - Extraction performance stats
                - Processing history
                """)
    
    except Exception as e:
        st.error(f"Error loading statistics: {str(e)}")


def display_qa_guidance():
    """Settings & Q&A page"""
    st.title("⚙️ Settings & Q&A")
    
    if not st.session_state.api_connected:
        st.error("❌ API is not connected. Please check the home page.")
        return
    
    tab1, tab2 = st.tabs(["Q&A Assistant", "Settings"])
    
    with tab1:
        st.subheader("❓ Document Format Q&A")
        st.markdown("""
        Ask questions about document formats, validation rules, and best practices.
        """)
        
        question = st.text_area(
            "Ask a question",
            placeholder="e.g., What are the best practices for PDF files?",
            height=100
        )
        
        if st.button("Get Answer"):
            if question:
                with st.spinner("Getting answer..."):
                    try:
                        response = requests.post(
                            f"{API_BASE_URL}/api/qa/question",
                            params={"question": question}
                        )
                        
                        if response.status_code == 200:
                            result = response.json()
                            st.success("✅ Answer Found")
                            st.markdown(f"**Q:** {result['question']}")
                            st.markdown(f"**A:** {result['answer']}")
                        else:
                            st.error("Could not find an answer")
                    
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
            else:
                st.warning("Please enter a question")
    
    with tab2:
        st.subheader("⚙️ Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            api_url = st.text_input("API URL", value=API_BASE_URL)
            st.caption(f"Current: {API_BASE_URL}")
        
        with col2:
            st.markdown("**System Info**")
            st.text(f"Version: 1.0.0")
            st.text(f"Status: {'✅ Connected' if st.session_state.api_connected else '❌ Disconnected'}")
        
        st.divider()
        
        st.markdown("""
        ### 📖 Documentation
        - **Quick Start**: See QUICKSTART.md
        - **Full API**: See README.md
        - **Examples**: Check usage_examples.py
        
        ### 🚀 Backend Setup
        ```bash
        # Terminal 1: Start the API
        uvicorn backend.fastapi_server:app --host 0.0.0.0 --port 8000
        
        # Terminal 2: Start Streamlit
        streamlit run frontend/streamlit_app.py
        ```
        """)


# Main navigation
def main():
    # Sidebar navigation
    with st.sidebar:
        st.title("📄 Document Intelligence")
        st.markdown("---")
        
        page = st.radio(
            "Navigation",
            [
                "🏠 Home",
                "📄 Document Analysis",
                "🔑 Keyword Management",
                "📊 Statistics",
                "⚙️ Q&A & Settings"
            ]
        )
        
        st.markdown("---")
        
        # Status
        if check_api_health():
            st.success("✅ API: Connected")
            st.session_state.api_connected = True
        else:
            st.error("❌ API: Disconnected")
            st.session_state.api_connected = False
        
        st.markdown("---")
        st.caption("Made with ❤️ using Streamlit + FastAPI")
    
    # Page routing
    if page == "🏠 Home":
        display_home()
    elif page == "📄 Document Analysis":
        display_document_analysis()
    elif page == "🔑 Keyword Management":
        display_keyword_management()
    elif page == "📊 Statistics":
        display_statistics()
    elif page == "⚙️ Q&A & Settings":
        display_qa_guidance()


if __name__ == "__main__":
    main()
