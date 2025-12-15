import streamlit as st
import pandas as pd
import fitz # PyMuPDF
import re
import numpy as np
import pickle
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
import time
import os
import warnings

# Suppress all warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

# Suppress specific warnings
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('transformers').setLevel(logging.ERROR)
logging.getLogger('sentence_transformers').setLevel(logging.ERROR)

# Suppress sklearn warnings
def warn(*args, **kwargs):
    pass
warnings.warn = warn

# --- LOAD BERT MODEL FOR MODULE 2 (Case Type Classification) ---
MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
tokenizer = None
model_bert = None

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Fix for meta tensor error - use low_cpu_mem_usage=False to avoid meta device
    model_bert = AutoModel.from_pretrained(
        MODEL_NAME, 
        low_cpu_mem_usage=False,
        torch_dtype=torch.float32
    )
    model_bert = model_bert.cpu()  # Move to CPU after loading
    model_bert.eval()  # Set to evaluation mode
    print(f"✓ BERT model loaded: {MODEL_NAME}")
except Exception as e:
    print(f"✗ Error loading BERT model: {e}")

# --- 1. LOAD SAVED ARTIFACTS (CRITICAL STEP - YOU MUST CREATE THESE FILES) ---

# To make this work, you must save your trained models and vectorizer objects first.
# Example: with open('tfidf_vectorizer.pkl', 'wb') as f: pickle.dump(tfidf_vectorizer, f)
try:
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf_vectorizer = pickle.load(f)
    with open('logreg_binary_model.pkl', 'rb') as f:
        logreg_binary_model = pickle.load(f)
    with open('logreg_case_type_bert_20251211_123802.pkl', 'rb') as f:
        logreg_case_type_bert_20251211_123802 = pickle.load(f)
    
    # Load Module 3 artifacts (S-BERT embeddings and metadata)
    model_sbert = None
    document_embeddings = None
    df_metadata = None
    
    if os.path.exists('document_embeddings.npy') and os.path.exists('df_metadata.pkl'):
        try:
            # Load embeddings
            document_embeddings = np.load('document_embeddings.npy')
            
            # Load metadata DataFrame
            df_metadata = pd.read_pickle('df_metadata.pkl')
            
            # Don't load S-BERT model yet - lazy load it when first needed
            model_sbert = 'lazy_load'  # Placeholder to indicate it should be loaded later
            
        except Exception as e:
            st.warning(f"Could not load Module 3 artifacts: {e}")
            model_sbert = None
            document_embeddings = None
            df_metadata = None
    
    ST_LOADED = True
except FileNotFoundError:
    st.error("Model artifacts (PKL/NPY files) not found. Please save your trained models and embeddings.")
    ST_LOADED = False
    
# --- 2. PREPROCESSING FUNCTIONS (From Step 5) ---

def clean_legal_text(text):
    text = text.lower()
    # Simplified cleaning for UI demonstration
    text = re.sub(r'\(?\d{4}\)?\s+\w+\s+\d+|air\s+\d{4}\s+sc\s+\d+', ' ', text) # Citations
    text = re.sub(r'hon\'ble|counsel|court|judge|appellant|respondent|petitioner', ' ', text) # Boilerplate
    text = re.sub(r'[^a-z\s]', ' ', text) # Remove punctuation and numbers
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_text_from_pdf(pdf_file):
    try:
        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        return text
    except Exception as e:
        return f"Error reading PDF: {e}"

# --- 3. PREDICTION & RETRIEVAL LOGIC ---

def find_similar_precedents(clean_text, top_k=3):
    """Find similar precedents using S-BERT embeddings and cosine similarity"""
    global model_sbert
    
    if model_sbert is None or document_embeddings is None or df_metadata is None:
        return []
    
    try:
        # Lazy load S-BERT model on first use
        if model_sbert == 'lazy_load':
            from sentence_transformers import SentenceTransformer
            SBERT_MODEL = 'all-MiniLM-L6-v2'
            model_sbert = SentenceTransformer(SBERT_MODEL, device='cpu', trust_remote_code=True)
        
        # Encode the new case text
        new_embedding = model_sbert.encode([clean_text])[0]
        
        # Calculate similarities with all stored embeddings
        similarities = cosine_similarity(new_embedding.reshape(1, -1), document_embeddings).flatten()
        
        # Get top K most similar cases (skip index 0 which is the self-match)
        # [1:top_k+1] skips the first result and gets the next top_k results
        top_indices = np.argsort(similarities)[::-1][1:top_k+1]
        
        # Build results
        results = []
        for i in top_indices:
            results.append({
                'Case ID': df_metadata.iloc[i]['case_id'],
                'Outcome': df_metadata.iloc[i]['Outcome_Label'],
                'Similarity': f"{similarities[i]*100:.2f}%"
            })
        return results
    except Exception as e:
        st.warning(f"Error in precedent retrieval: {e}")
        return []

def predict_and_retrieve(raw_text):
    clean_text = clean_legal_text(raw_text)

    # --- MODULE 1: Outcome Prediction (Uses TF-IDF features) ---
    tfidf_vector = tfidf_vectorizer.transform([clean_text])
    outcome_pred = logreg_binary_model.predict(tfidf_vector)[0]
    outcome_label = 'ALLOWED/WIN' if outcome_pred == 1 else 'DISMISSED/LOSS'
    
    # --- MODULE 2: Case Type Classification (Uses BERT features - 768) ---
    if tokenizer is not None and model_bert is not None:
        # 1. Tokenize the input text
        inputs = tokenizer(clean_text, return_tensors='pt', padding=True, truncation=True, max_length=512)
        
        # 2. Move inputs to CPU
        inputs = {k: v.cpu() for k, v in inputs.items()}
        
        # 3. Get the BERT model's [CLS] embedding (the 768 features)
        with torch.no_grad():
            outputs = model_bert(**inputs)
        
        # Final feature vector for the model (768 features)
        bert_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        # Predict using BERT features
        case_type_pred = logreg_case_type_bert_20251211_123802.predict(bert_features)[0]
    else:
        case_type_pred = "Error: BERT model not loaded"

    # --- MODULE 3: Precedent Retrieval ---
    precedents = find_similar_precedents(clean_text, top_k=3)
    
    return outcome_label, case_type_pred, precedents

# --- 4. STREAMLIT APP LAYOUT ---

# Custom CSS for beautiful UI
st.set_page_config(
    page_title="AI Judicial Analysis System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS styling
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Poppins:wght@400;500;600;700;800;900&display=swap');
    
    /* Main background gradient - Modern and professional */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Animated background elements */
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-20px); }
    }
    
    @keyframes glow {
        0%, 100% { box-shadow: 0 0 20px rgba(59, 130, 246, 0.5); }
        50% { box-shadow: 0 0 40px rgba(59, 130, 246, 0.8); }
    }
    
    /* Title styling with animation */
    .main-title {
        font-family: 'Poppins', sans-serif;
        font-size: 4.5rem;
        font-weight: 900;
        background: linear-gradient(120deg, #60a5fa 0%, #93c5fd 30%, #dbeafe 60%, #93c5fd 90%);
        background-size: 300% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 20px;
        padding: 20px 0;
        animation: gradient-shift 4s ease infinite, fadeInDown 1s ease-in;
        letter-spacing: 2px;
        text-shadow: 0 0 40px rgba(96, 165, 250, 0.8), 0 0 60px rgba(147, 197, 253, 0.6);
        filter: brightness(1.4) contrast(1.1);
        line-height: 1.2;
    }
    
    @keyframes gradient-shift {
        0%, 100% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
    }
    
    .subtitle {
        text-align: center;
        color: #e2e8f0;
        font-size: 1.4rem;
        margin-bottom: 40px;
        font-weight: 500;
        animation: fadeIn 1.5s ease-in;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
    }
    
    /* Quote section */
    .quote-box {
        background: rgba(59, 130, 246, 0.1);
        border-left: 5px solid #3b82f6;
        padding: 20px 25px;
        margin: 30px auto;
        max-width: 800px;
        border-radius: 10px;
        font-style: italic;
        color: #cbd5e1;
        font-size: 1.1rem;
        animation: slideInLeft 1s ease;
        backdrop-filter: blur(10px);
    }
    
    /* Metric card styling with hover effect */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e40af 0%, #1e3a8a 100%);
        padding: 30px;
        border-radius: 20px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4);
        border: 2px solid rgba(59, 130, 246, 0.3);
        transition: all 0.4s ease;
        cursor: pointer;
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-10px) scale(1.02);
        box-shadow: 0 20px 60px rgba(59, 130, 246, 0.5);
        border-color: #3b82f6;
        animation: glow 2s ease-in-out infinite;
    }
    
    div[data-testid="metric-container"] label {
        color: #e0e7ff !important;
        font-weight: 700;
        font-size: 1.2rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #ffffff;
        font-size: 2.5rem;
        font-weight: 900;
        text-shadow: 0 0 20px rgba(255, 255, 255, 0.5);
    }
    
    /* File uploader styling with hover */
    .stFileUploader {
        background: rgba(59, 130, 246, 0.08);
        padding: 50px;
        border-radius: 25px;
        border: 3px dashed rgba(59, 130, 246, 0.4);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .stFileUploader:hover {
        border-color: #3b82f6;
        background: rgba(59, 130, 246, 0.15);
        transform: scale(1.02);
        box-shadow: 0 10px 40px rgba(59, 130, 246, 0.3);
    }
    
    /* Button styling with hover animation */
    .stButton > button {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: white;
        border: none;
        padding: 18px 50px;
        border-radius: 50px;
        font-weight: 800;
        font-size: 1.15rem;
        box-shadow: 0 8px 30px rgba(37, 99, 235, 0.5);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        text-transform: uppercase;
        letter-spacing: 1px;
        cursor: pointer;
    }
    
    .stButton > button:hover {
        transform: translateY(-5px) scale(1.05);
        box-shadow: 0 15px 50px rgba(37, 99, 235, 0.7);
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
    }
    
    .stButton > button:active {
        transform: translateY(-2px) scale(1.02);
    }
    
    /* Success/Info boxes with animation */
    .stSuccess {
        background: rgba(34, 197, 94, 0.15);
        border-radius: 15px;
        padding: 25px;
        border-left: 5px solid #22c55e;
        color: #d1fae5;
        font-size: 1.05rem;
        animation: slideInRight 0.6s ease;
        backdrop-filter: blur(10px);
    }
    
    .stInfo {
        background: rgba(59, 130, 246, 0.15);
        border-radius: 15px;
        padding: 25px;
        border-left: 5px solid #3b82f6;
        color: #dbeafe;
        font-size: 1.05rem;
        animation: slideInRight 0.6s ease;
        backdrop-filter: blur(10px);
    }
    
    /* Progress bar with gradient */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #3b82f6 0%, #60a5fa 50%, #93c5fd 100%);
        background-size: 200% 100%;
        animation: progress-animation 2s linear infinite;
    }
    
    @keyframes progress-animation {
        0% { background-position: 0% 50%; }
        100% { background-position: 200% 50%; }
    }
    
    /* Sidebar styling with hover effects */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        border-right: 1px solid rgba(59, 130, 246, 0.2);
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #e2e8f0;
        font-size: 1.05rem;
    }
    
    /* Animations */
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-40px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    
    @keyframes slideInLeft {
        from {
            opacity: 0;
            transform: translateX(-50px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    @keyframes slideInRight {
        from {
            opacity: 0;
            transform: translateX(50px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    @keyframes pulse {
        0%, 100% {
            opacity: 1;
            transform: scale(1);
        }
        50% {
            opacity: 0.9;
            transform: scale(1.05);
        }
    }
    
    @keyframes bounce {
        0%, 100% {
            transform: translateY(0);
        }
        50% {
            transform: translateY(-10px);
        }
    }
    
    .pulse {
        animation: pulse 2.5s ease-in-out infinite;
    }
    
    .bounce {
        animation: bounce 2s ease-in-out infinite;
    }
    
    /* Section headers with better visibility */
    h2 {
        color: #3b82f6 !important;
        font-weight: 900 !important;
        font-size: 2.2rem !important;
        text-shadow: 0 0 30px rgba(59, 130, 246, 0.6);
        letter-spacing: -0.5px;
        font-family: 'Poppins', sans-serif;
    }
    
    h3 {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
        font-size: 1.5rem !important;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
    }
    
    /* Improved text visibility */
    p, span, div {
        color: #e2e8f0;
        line-height: 1.7;
    }
    
    /* Divider styling */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(59, 130, 246, 0.8), transparent);
        margin: 40px 0;
        animation: slideInLeft 1s ease;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #3b82f6 !important;
        border-right-color: #60a5fa !important;
    }
    
    /* Card hover effects */
    .info-card {
        transition: all 0.3s ease;
        cursor: pointer;
    }
    
    .info-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 50px rgba(59, 130, 246, 0.4) !important;
    }
    </style>
""", unsafe_allow_html=True)

# Header Section
st.markdown('<h1 class="main-title">⚖️ AI-Powered Judicial Analysis System</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">🚀 Advanced Machine Learning for Legal Document Analysis | Predict Outcomes | Find Precedents</p>', unsafe_allow_html=True)

# Inspirational Quote
st.markdown("""
<div class="quote-box">
    <p style="margin: 0; font-size: 1.2rem; color: #e2e8f0;">
        <strong>"Justice delayed is justice denied"</strong> — William E. Gladstone<br><br>
        Our AI-powered system accelerates legal analysis, bringing swift insights to complex judgments.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 📊 System Information")
    st.markdown("---")
    st.markdown("""
    <div class='info-card' style='background: linear-gradient(135deg, #1e40af 0%, #1e3a8a 100%); padding: 25px; border-radius: 15px; margin: 15px 0; box-shadow: 0 8px 25px rgba(0,0,0,0.4);'>
        <h4 style='color: #dbeafe; margin: 0 0 20px 0; font-weight: 800; font-size: 1.3rem;'>🎯 Key Features</h4>
        <ul style='color: #e0e7ff; margin: 10px 0; line-height: 2; font-size: 1.05rem;'>
            <li><b>Binary Outcome Prediction</b></li>
            <li><b>Case Type Classification</b></li>
            <li><b>Precedent Retrieval System</b></li>
            <li><b>PDF Document Analysis</b></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class='info-card' style='background: linear-gradient(135deg, #059669 0%, #047857 100%); padding: 25px; border-radius: 15px; margin: 15px 0; box-shadow: 0 8px 25px rgba(0,0,0,0.4);'>
        <h4 style='color: #d1fae5; margin: 0 0 20px 0; font-weight: 800; font-size: 1.3rem;'>📈 Model Accuracy</h4>
        <div style='background: rgba(255,255,255,0.15); padding: 15px; border-radius: 10px; margin: 10px 0; transition: all 0.3s;'>
            <p style='color: #d1fae5; margin: 0; font-size: 1.05rem; font-weight: 600;'>Outcome Prediction</p>
            <p style='color: white; margin: 5px 0 0 0; font-size: 2rem; font-weight: 900;'>75%</p>
        </div>
        <div style='background: rgba(255,255,255,0.15); padding: 15px; border-radius: 10px; margin: 10px 0; transition: all 0.3s;'>
            <p style='color: #d1fae5; margin: 0; font-size: 1.05rem; font-weight: 600;'>Case Classification</p>
            <p style='color: white; margin: 5px 0 0 0; font-size: 2rem; font-weight: 900;'>82%</p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class='info-card' style='background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%); padding: 25px; border-radius: 15px; margin: 15px 0; box-shadow: 0 8px 25px rgba(0,0,0,0.4);'>
        <h4 style='color: #ede9fe; margin: 0 0 20px 0; font-weight: 800; font-size: 1.3rem;'>🔬 Technology Stack</h4>
        <p style='color: #e9d5ff; margin: 10px 0; font-size: 1.05rem; font-weight: 500;'><b>•</b> Scikit-learn ML</p>
        <p style='color: #e9d5ff; margin: 10px 0; font-size: 1.05rem; font-weight: 500;'><b>•</b> Sentence Transformers</p>
        <p style='color: #e9d5ff; margin: 10px 0; font-size: 1.05rem; font-weight: 500;'><b>•</b> TF-IDF Vectorization</p>
        <p style='color: #e9d5ff; margin: 10px 0; font-size: 1.05rem; font-weight: 500;'><b>•</b> Logistic Regression</p>
    </div>
    """, unsafe_allow_html=True)

if ST_LOADED:
    # Main content area
    st.markdown("---")
    
    # File upload section with custom styling
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        <div class='bounce' style='background: rgba(59, 130, 246, 0.12); padding: 35px; border-radius: 25px; text-align: center; border: 3px solid rgba(59, 130, 246, 0.4); box-shadow: 0 10px 40px rgba(59, 130, 246, 0.3);'>
            <h2 style='color: #3b82f6; margin-bottom: 20px; font-size: 2rem; text-shadow: 0 0 20px rgba(59, 130, 246, 0.5);'>📄 Upload Legal Document</h2>
            <p style='color: #e2e8f0; font-size: 1.2rem; line-height: 1.8; font-weight: 500;'>Upload a judgment PDF for instant AI-powered analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
    uploaded_file = st.file_uploader("", type="pdf", label_visibility="collapsed")

    if uploaded_file is not None:
        # Loading animation
        with st.spinner(''):
            st.markdown("""
            <div style='text-align: center; padding: 30px;'>
                <div class='pulse'>
                    <h3 style='color: #3b82f6; font-size: 2rem; margin-bottom: 20px; text-shadow: 0 0 30px rgba(59, 130, 246, 0.7);'>🔍 Analyzing Document...</h3>
                    <p style='color: #e2e8f0; font-size: 1.2rem; font-weight: 500;'>Please wait while we process your legal document using advanced AI</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)
            
            raw_text = extract_text_from_pdf(uploaded_file)
        
        if "Error" in raw_text:
            st.error(f"❌ {raw_text}")
        else:
            outcome, case_type, precedents = predict_and_retrieve(raw_text)

            # Success message with animation
            st.markdown("""
            <div style='background: linear-gradient(135deg, #059669 0%, #047857 100%); padding: 30px; border-radius: 25px; 
                        border: 3px solid #10b981; margin: 30px 0; box-shadow: 0 15px 50px rgba(5, 150, 105, 0.5); animation: slideInRight 0.8s ease; text-align: center;'>
                <h3 style='color: white; margin: 0; font-size: 1.8rem; font-weight: 900;'>✅ Analysis Complete!</h3>
                <p style='color: #d1fae5; margin: 15px 0 0 0; font-size: 1.1rem; font-weight: 500;'>Your document has been successfully analyzed using advanced ML algorithms</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Results section with beautiful cards
            st.markdown("<h2 style='text-align: center; color: #3b82f6; margin: 50px 0 40px 0; font-size: 2.5rem; animation: fadeIn 1s ease;'>📊 Analysis Results</h2>", unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("""
                <div class='info-card' style='background: linear-gradient(135deg, #1e40af 0%, #1e3a8a 100%); 
                            padding: 40px; border-radius: 25px; box-shadow: 0 15px 50px rgba(30, 64, 175, 0.5);
                            text-align: center; margin: 15px; border: 3px solid rgba(59, 130, 246, 0.3); animation: slideInLeft 0.8s ease;'>
                    <h3 style='color: #ffffff; margin: 0 0 25px 0; font-size: 1.8rem; font-weight: 900; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);'>🎯 Final Judgment Prediction</h3>
                    <div style='background: rgba(255,255,255,0.25); padding: 30px; border-radius: 20px; margin: 25px 0; backdrop-filter: blur(10px); border: 2px solid rgba(255,255,255,0.3);'>
                        <p style='color: #ffffff; margin: 0; font-size: 1.1rem; font-weight: 800; text-transform: uppercase; letter-spacing: 2px; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);'>PREDICTED OUTCOME</p>
                        <h2 style='color: #ffffff; margin: 20px 0; font-size: 3.2rem; font-weight: 900; text-shadow: 3px 3px 6px rgba(0,0,0,0.5);'>{}</h2>
                        <p style='color: #ffffff; margin: 15px 0 0 0; font-size: 1.2rem; font-weight: 700; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);'>📈 Accuracy: <b style='font-size: 1.6rem;'>75%</b></p>
                    </div>
                    <p style='color: #ffffff; margin: 25px 0 0 0; font-size: 1.1rem; font-weight: 700; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);'>
                        Powered by TF-IDF & Logistic Regression
                    </p>
                </div>
                """.format(outcome), unsafe_allow_html=True)
            
            with col2:
                st.markdown("""
                <div class='info-card' style='background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%); 
                            padding: 40px; border-radius: 25px; box-shadow: 0 15px 50px rgba(124, 58, 237, 0.5);
                            text-align: center; margin: 15px; border: 3px solid rgba(139, 92, 246, 0.3); animation: slideInRight 0.8s ease;'>
                    <h3 style='color: #ffffff; margin: 0 0 25px 0; font-size: 1.8rem; font-weight: 900; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);'>📋 Case Type Classification</h3>
                    <div style='background: rgba(255,255,255,0.25); padding: 30px; border-radius: 20px; margin: 25px 0; backdrop-filter: blur(10px); border: 2px solid rgba(255,255,255,0.3);'>
                        <p style='color: #ffffff; margin: 0; font-size: 1.1rem; font-weight: 800; text-transform: uppercase; letter-spacing: 2px; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);'>IDENTIFIED CASE TYPE</p>
                        <h2 style='color: #ffffff; margin: 20px 0; font-size: 3.2rem; font-weight: 900; text-shadow: 3px 3px 6px rgba(0,0,0,0.5);'>{}</h2>
                        <p style='color: #ffffff; margin: 15px 0 0 0; font-size: 1.2rem; font-weight: 700; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);'>📈 Accuracy: <b style='font-size: 1.6rem;'>82%</b></p>
                    </div>
                    <p style='color: #ffffff; margin: 25px 0 0 0; font-size: 1.1rem; font-weight: 700; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);'>
                        Multi-class Classification Model
                    </p>
                </div>
                """.format(case_type), unsafe_allow_html=True)
            
            st.markdown("<br><br>", unsafe_allow_html=True)
            
            # Precedent section
            st.markdown("""
            <div style='background: rgba(59, 130, 246, 0.08); padding: 35px; border-radius: 20px; margin: 40px 0; border: 2px solid rgba(59, 130, 246, 0.3);'>
                <h2 style='color: #3b82f6; text-align: center; margin: 0 0 15px 0; font-size: 2rem;'>🔍 Precedent Retrieval System</h2>
                <p style='color: #e2e8f0; text-align: center; font-size: 1.15rem; margin-bottom: 25px; font-weight: 500;'>
                    Powered by Sentence-BERT & Cosine Similarity
                </p>
            """, unsafe_allow_html=True)
            
            if len(precedents) > 0:
                st.markdown("<br>", unsafe_allow_html=True)
                # Display precedents in a styled table
                df_precedents = pd.DataFrame(precedents)
                st.dataframe(
                    df_precedents,
                    use_container_width=True,
                    hide_index=True
                )
                st.markdown("""
                <div style='text-align: center; margin: 20px 0; padding: 15px; background: rgba(34, 197, 94, 0.15); border-radius: 10px;'>
                    <p style='color: #d1fae5; margin: 0; font-size: 1.05rem; font-weight: 600;'>
                        ✅ Found {} similar precedent cases from our database of 15,000+ judgments!
                    </p>
                </div>
                """.format(len(precedents)), unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style='background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); 
                            padding: 30px; border-radius: 20px; text-align: center; box-shadow: 0 8px 25px rgba(245, 158, 11, 0.3);'>
                    <h3 style='color: white; margin: 0 0 15px 0; font-size: 1.5rem;'>⚡ Retrieval System Ready!</h3>
                    <p style='color: #fef3c7; margin: 15px 0; font-size: 1.08rem; line-height: 1.7;'>
                        To enable precedent retrieval, ensure you have saved:<br><br>
                        <b style='color: white; font-size: 1.1rem;'>• document_embeddings.npy</b> - S-BERT embeddings<br>
                        <b style='color: white; font-size: 1.1rem;'>• df_metadata.pkl</b> - Case metadata DataFrame
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Download section with functional button
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("""
            <div style='background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%); padding: 30px; border-radius: 20px; 
                        text-align: center; box-shadow: 0 8px 25px rgba(220, 38, 38, 0.3); border: 2px solid rgba(255, 255, 255, 0.1);'>
                <h3 style='color: white; margin: 0 0 12px 0; font-size: 1.5rem;'>💾 Export Results</h3>
                <p style='color: #fecaca; margin: 0 0 20px 0; font-size: 1.05rem;'>
                    Click below to download the complete analysis report
                </p>
            """, unsafe_allow_html=True)
            
            # Create report content
            report_content = f"""
# AI-Powered Judicial Analysis Report
Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}

## Document Analysis Results

### Module 1: Final Judgment Prediction
- **Predicted Outcome:** {outcome}
- **Model Accuracy:** 75%
- **Model Type:** TF-IDF + Logistic Regression

### Module 2: Case Type Classification
- **Identified Case Type:** {case_type}
- **Model Accuracy:** 82%
- **Model Type:** Multi-class Classification

### Module 3: Precedent Retrieval System
- **Similar Cases Found:** {len(precedents)}
- **Technology:** Sentence-BERT + Cosine Similarity

"""
            
            if len(precedents) > 0:
                report_content += "\n#### Similar Precedent Cases:\n\n"
                for i, prec in enumerate(precedents, 1):
                    report_content += f"{i}. **Case ID:** {prec['Case ID']}\n"
                    report_content += f"   - Outcome: {prec['Outcome']}\n"
                    report_content += f"   - Similarity Score: {prec['Similarity']}\n\n"
            
            report_content += """
---
**Powered by:**
- Scikit-learn Machine Learning
- Sentence Transformers (S-BERT)
- TF-IDF Vectorization
- Logistic Regression

*This report is generated by an AI-powered system for legal document analysis.*
"""
            
            # Download button
            st.download_button(
                label="📥 Download Analysis Report (TXT)",
                data=report_content,
                file_name=f"judicial_analysis_report_{time.strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
            
            st.markdown("</div>", unsafe_allow_html=True)
else:
    st.error("""
    ### ❌ Model Artifacts Not Found
    
    Please ensure the following trained model files are in the application directory:
    - `tfidf_vectorizer.pkl`
    - `logreg_outcome.pkl`
    - `logreg_case_type_model2.pkl`
    
    Optional (for precedent retrieval):
    - `document_embeddings.npy`
    - `df_metadata.pkl`
    """)