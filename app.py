import streamlit as st
import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from collections import defaultdict

# ✅ Download NLTK data at module level
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
 
# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TextLens · AI Summarizer",
    page_icon="🔍",
    layout="centered"
)
 
# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');
 
/* ── Root & Body ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
 
.stApp {
    background: #0e0e11;
}
 
/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 3rem;
    padding-bottom: 3rem;
    max-width: 780px;
}
 
/* ── Hero Header ── */
.hero {
    text-align: center;
    padding: 2.5rem 0 2rem;
}
.hero-badge {
    display: inline-block;
    background: rgba(139, 92, 246, 0.15);
    border: 1px solid rgba(139, 92, 246, 0.4);
    color: #a78bfa;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 5px 14px;
    border-radius: 20px;
    margin-bottom: 1.2rem;
}
.hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 3.2rem;
    color: #f5f5f5;
    line-height: 1.15;
    margin: 0 0 0.8rem;
    letter-spacing: -0.02em;
}
.hero h1 span {
    color: #8b5cf6;
    font-style: italic;
}
.hero p {
    color: #888;
    font-size: 1rem;
    font-weight: 300;
    margin: 0;
}
 
/* ── Cards ── */
.card {
    background: #17171c;
    border: 1px solid #2a2a35;
    border-radius: 16px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.25rem;
}
.card-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #555;
    margin-bottom: 0.75rem;
}
 
/* ── Text Area ── */
.stTextArea textarea {
    background: #0e0e11 !important;
    border: 1px solid #2a2a35 !important;
    border-radius: 10px !important;
    color: #e8e8e8 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    line-height: 1.7 !important;
    padding: 14px 16px !important;
    resize: vertical !important;
    transition: border-color 0.2s !important;
}
.stTextArea textarea:focus {
    border-color: #7c3aed !important;
    box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.15) !important;
}
.stTextArea textarea::placeholder { color: #444 !important; }
.stTextArea label { display: none !important; }
 
/* ── Slider ── */
.stSlider > div > div > div > div {
    background: #7c3aed !important;
}
.stSlider [data-testid="stThumbValue"] {
    color: #a78bfa !important;
    font-weight: 600 !important;
}
.stSlider label { display: none !important; }
 
/* ── Button ── */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #7c3aed 0%, #5b21b6 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.8rem 2rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    margin-top: 0.5rem !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(124, 58, 237, 0.4) !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
}
 
/* ── Result Box ── */
.result-card {
    background: linear-gradient(135deg, #13111c 0%, #0f0d1a 100%);
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 16px;
    padding: 1.75rem 2rem;
    margin-top: 1.25rem;
    position: relative;
    overflow: hidden;
}
.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #7c3aed, #a78bfa, #7c3aed);
}
.result-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 1rem;
}
.result-dot {
    width: 8px; height: 8px;
    background: #7c3aed;
    border-radius: 50%;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}
.result-title {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #7c3aed;
}
.result-text {
    color: #d4d4d8;
    font-size: 1rem;
    line-height: 1.8;
    font-weight: 300;
}
.result-meta {
    display: flex;
    gap: 1.5rem;
    margin-top: 1.25rem;
    padding-top: 1rem;
    border-top: 1px solid #2a2a35;
}
.meta-item {
    font-size: 12px;
    color: #555;
}
.meta-item strong {
    color: #888;
    font-weight: 500;
}
 
/* ── Warning ── */
.stWarning {
    background: rgba(234, 179, 8, 0.08) !important;
    border: 1px solid rgba(234, 179, 8, 0.2) !important;
    border-radius: 10px !important;
    color: #ca8a04 !important;
}
 
/* ── Divider ── */
hr {
    border: none;
    border-top: 1px solid #1e1e26;
    margin: 0.5rem 0;
}
 
/* ── Slider label override ── */
.slider-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.4rem;
}
.slider-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #555;
}
</style>
""", unsafe_allow_html=True)
 
 
# ─── SUMMARIZER ─────────────────────────────────────────────────────────────
def summarize(text, num_sentences=3):
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text, len(sentences), len(text.split())
 
    words = word_tokenize(text.lower())
    stop_words = set(stopwords.words('english'))
    punctuations = set(string.punctuation)
 
    filtered_words = [w for w in words if w not in stop_words and w not in punctuations]
 
    freq = defaultdict(int)
    for word in filtered_words:
        freq[word] += 1
 
    sentence_score = defaultdict(int)
    for sentence in sentences:
        for word in word_tokenize(sentence.lower()):
            if word in freq:
                sentence_score[sentence] += freq[word]
 
    ranked = sorted(sentence_score, key=sentence_score.get, reverse=True)
    top = set(ranked[:num_sentences])
    ordered = [s for s in sentences if s in top]
    result = " ".join(ordered)
 
    return result, len(ordered), len(result.split())
 
 
# ─── UI ─────────────────────────────────────────────────────────────────────
 
st.markdown("""
<div class="hero">
    <div class="hero-badge">🔍 NLP Powered</div>
    <h1>Smart <span>Summarizer</span></h1>
    <p>Paste any article or text — get the key ideas in seconds</p>
</div>
""", unsafe_allow_html=True)
 
 
# Input card
st.markdown('<div class="card"><div class="card-label">Your Text</div>', unsafe_allow_html=True)
text = st.text_area("input", placeholder="Paste your article, essay, or any text here...", height=220, label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)
 
# Settings card
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="slider-row"><span class="slider-label">Summary Length</span></div>', unsafe_allow_html=True)
num_sentences = st.slider("sentences", 1, 8, 3, label_visibility="collapsed")
st.markdown(f'<p style="font-size:13px; color:#555; margin-top:-0.5rem;">{num_sentences} sentence{"s" if num_sentences > 1 else ""} in output</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)
 
# Generate button
generate = st.button("✦ Generate Summary")
 
# Output
if generate:
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analyzing text..."):
            result, sent_count, word_count = summarize(text, num_sentences)
 
        orig_words = len(text.split())
        reduction = round((1 - word_count / orig_words) * 100) if orig_words > 0 else 0
 
        st.markdown(f"""
        <div class="result-card">
            <div class="result-header">
                <div class="result-dot"></div>
                <span class="result-title">Summary</span>
            </div>
            <div class="result-text">{result}</div>
            <div class="result-meta">
                <div class="meta-item"><strong>{sent_count}</strong> sentences</div>
                <div class="meta-item"><strong>{word_count}</strong> words</div>
                <div class="meta-item"><strong>{reduction}%</strong> shorter</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
 