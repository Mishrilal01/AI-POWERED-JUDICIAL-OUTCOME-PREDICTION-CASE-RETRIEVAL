# Module 2 BERT Integration - Changes Made to app.py

## Summary
Successfully integrated BERT-based Case-Type Classification into Module 2 of app.py, replacing the old TF-IDF approach with proper 768-feature BERT embeddings.

---

## Changes Made

### 1. **Added Required Imports** (Lines 7-8)
```python
import torch
from transformers import AutoTokenizer, AutoModel
```

### 2. **Added BERT Global Configuration** (After line 28)
```python
# --- GLOBAL CONFIGURATION FOR BERT (Module 2) ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BERT_MODEL_NAME = "nlpaueb/legal-bert-base-uncased"

# Load BERT Feature Extractor
BERT_tokenizer = None
BERT_model = None

try:
    st.info(f"Loading BERT Tokenizer and Model: {BERT_MODEL_NAME} on {device}...")
    BERT_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    BERT_model = AutoModel.from_pretrained(BERT_MODEL_NAME).to(device)
    st.success("BERT Feature Extractor loaded successfully.")
except Exception as e:
    st.error(f"Error loading BERT components: {e}")
    BERT_tokenizer = None
    BERT_model = None
```

### 3. **Added BERT Embedding Function** (After line 90)
```python
def get_bert_embedding_for_single_text(text):
    """
    Generates the 768-feature vector for a single text input using Legal-BERT.
    This is used for Module 2: Case-Type Classification with BERT features.
    """
    if BERT_model is None or BERT_tokenizer is None:
        st.error("BERT model not loaded. Cannot generate embeddings.")
        return None
    
    # Set model to evaluation mode
    BERT_model.eval()
    
    # 1. Tokenize the input (must be wrapped in a list for batch processing)
    inputs = BERT_tokenizer(
        [text],
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=512
    )
    
    # 2. Move tensors to the defined device (CPU/GPU)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 3. Get the embedding without gradient tracking
    with torch.no_grad():
        outputs = BERT_model(**inputs)
    
    # 4. Extract the [CLS] token output (index 0) and convert to numpy array
    # This results in a (1, 768) array
    embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
    
    return embedding
```

### 4. **Updated predict_and_retrieve Function** (Line 185+)

**OLD CODE (CAUSING ERROR):**
```python
def predict_and_retrieve(raw_text):
    clean_text = clean_legal_text(raw_text)

    # A. Module 1 & 2 (Prediction)
    tfidf_vector = tfidf_vectorizer.transform([clean_text])
    
    outcome_pred = logreg_binary_model.predict(tfidf_vector)[0]
    case_type_pred = logreg_case_type_bert_20251211_123802.predict(tfidf_vector)[0]  # ❌ WRONG!
    
    outcome_label = 'ALLOWED/WIN' if outcome_pred == 1 else 'DISMISSED/LOSS'
    precedents = find_similar_precedents(clean_text, top_k=3)
    return outcome_label, case_type_pred, precedents
```

**NEW CODE (FIXED):**
```python
def predict_and_retrieve(raw_text):
    clean_text = clean_legal_text(raw_text)

    # A. Module 1 (Outcome Prediction using TF-IDF)
    tfidf_vector = tfidf_vectorizer.transform([clean_text])
    outcome_pred = logreg_binary_model.predict(tfidf_vector)[0]
    outcome_label = 'ALLOWED/WIN' if outcome_pred == 1 else 'DISMISSED/LOSS'
    
    # B. Module 2 (Case-Type Classification using BERT)
    # Generate 768-feature BERT embedding for the input text
    bert_embedding = get_bert_embedding_for_single_text(clean_text)  # ✅ CORRECT!
    
    if bert_embedding is not None:
        # Predict using the BERT embedding (768 features)
        case_type_pred = logreg_case_type_bert_20251211_123802.predict(bert_embedding)[0]
    else:
        case_type_pred = "Error: BERT model not available"

    # C. Module 3 (Precedent Retrieval)
    precedents = find_similar_precedents(clean_text, top_k=3)
    
    return outcome_label, case_type_pred, precedents
```

---

## What This Fixes

### The Problem
- **ValueError**: "X has 10746 features, but model is expecting 768 features"
- The old code was passing TF-IDF features (10,746 dimensions) to a model trained on BERT features (768 dimensions)

### The Solution
1. **Module 1** continues using TF-IDF → Logistic Regression (outcome prediction)
2. **Module 2** now uses BERT embeddings → Logistic Regression (case type classification)
3. **Module 3** continues using S-BERT → Cosine Similarity (precedent retrieval)

---

## Required Dependencies

Make sure these packages are installed in your virtual environment:

```bash
pip install torch transformers
```

Or if you need specific versions:
```bash
pip install torch>=2.0.0
pip install transformers>=4.30.0
```

---

## Model File Required

Ensure you have the trained model file in your project directory:
- **File**: `logreg_case_type_bert_20251211_123802.pkl`
- **Expected features**: 768 (from Legal-BERT)
- **Location**: Same directory as app.py

---

## Testing

After these changes:
1. Run the Streamlit app: `streamlit run app.py`
2. Upload a legal PDF document
3. Check that Module 2 now correctly classifies case types without errors

---

## Architecture Flow

```
User Input (PDF)
    ↓
Extract Text → Clean Text
    ↓
    ├─→ Module 1: TF-IDF (10,746 features) → Logistic Regression → Outcome
    ├─→ Module 2: BERT (768 features) → Logistic Regression → Case Type
    └─→ Module 3: S-BERT → Cosine Similarity → Similar Cases
```

---

## Notes

- **Device**: Automatically uses GPU if available, otherwise CPU
- **Model**: `nlpaueb/legal-bert-base-uncased` (legal domain-specific BERT)
- **Max Length**: 512 tokens (standard BERT limitation)
- **Embedding**: Uses [CLS] token representation (768 dimensions)

---

**Date**: December 11, 2025
**Status**: ✅ Integration Complete
