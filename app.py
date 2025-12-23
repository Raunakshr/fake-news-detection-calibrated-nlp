
import streamlit as st
import joblib, numpy as np, pandas as pd, re, io

# --- Optional Unicode-friendly cleaner if 'regex' exists ---
try:
    import regex as re_u
    def simple_clean(s: str) -> str:
        s = re_u.sub(r"[^\p{L}\s]", " ", str(s))
        return re_u.sub(r"\s+", " ", s).strip().lower()
except Exception:
    def simple_clean(s: str) -> str:
        s = re.sub(r"[^A-Za-z\s]", " ", str(s))
        return re.sub(r"\s+", " ", s).strip().lower()

# --- Modeling helpers for training (optional) ---
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

SEED = 42

TFIDF_WORD = dict(
    lowercase=True, strip_accents="unicode",
    sublinear_tf=True, smooth_idf=True,
    max_df=0.9, min_df=5, ngram_range=(1,2),
    max_features=200_000
)
TFIDF_CHAR = dict(
    analyzer="char_wb", ngram_range=(3,5),
    min_df=5, max_features=300_000
)

# ===========================
# Load default (pretrained) model
# ===========================
@st.cache_resource
def load_model():
    return joblib.load('linear_svm_calibrated.joblib')  # calibrated SVM (predict_proba)

# Active model handling (default to loaded model)
if "trained_model" not in st.session_state:
    st.session_state.trained_model = None
if "use_trained" not in st.session_state:
    st.session_state.use_trained = False

def get_active_model():
    if st.session_state.use_trained and st.session_state.trained_model is not None:
        return st.session_state.trained_model
    return load_model()

# ===========================
# Probability mapping by classes_
# ===========================
def map_probs(pipe, texts):
    probs = pipe.predict_proba(texts)
    # Prefer calibrated step if present
    cal = getattr(pipe, "named_steps", {}).get("cal", None)
    classes = getattr(cal, "classes_", None) if cal is not None else getattr(pipe, "classes_", None)
    if classes is None:
        classes = np.array([0,1])
    idx_real = int(np.where(classes == 1)[0]) if 1 in classes else 1
    idx_fake = 1 - idx_real
    return probs[:, idx_real], probs[:, idx_fake], classes

# ===========================
# Linear-like coefficient extraction for explanations
# (Calibrated-LinearSVM, LinearSVM, LogisticRegression, MultinomialNB)
# ===========================
from sklearn.calibration import CalibratedClassifierCV

def get_vec_and_weights(pipe):
    vec = getattr(pipe, "named_steps", {}).get("tfidf", None)
    if vec is None:
        return None, None
    clf = getattr(pipe, "named_steps", {}).get("cal", None) or getattr(pipe, "named_steps", {}).get("clf", None)
    weights = None
    if isinstance(clf, CalibratedClassifierCV):
        for cc in getattr(clf, "calibrated_classifiers_", []):
            est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if hasattr(est, "coef_"):
                weights = est.coef_.ravel()
                break
    elif hasattr(clf, "coef_"):
        weights = clf.coef_.ravel()
    elif hasattr(clf, "feature_log_prob_"):
        # MultinomialNB: class1 - class0 log-probs ~ weights
        w = clf.feature_log_prob_
        if w.shape[0] == 2:
            weights = (w[1] - w[0])
    return vec, weights

def explain_terms(pipe, text, top_k=8):
    vec, weights = get_vec_and_weights(pipe)
    if vec is None or weights is None:
        return [], []
    X = vec.transform([text]).toarray()[0]
    feats = vec.get_feature_names_out()
    contrib = X * weights
    nz = np.where(X != 0)[0]
    if nz.size == 0: return [], []
    pos_idx = nz[np.argsort(contrib[nz])[-top_k:]][::-1]  # → Real
    neg_idx = nz[np.argsort(contrib[nz])[:top_k]]         # → Fake
    pos = [(feats[i], float(contrib[i])) for i in pos_idx]
    neg = [(feats[i], float(contrib[i])) for i in neg_idx]
    return pos, neg

# ===========================
# UI
# ===========================
st.set_page_config(page_title='Fake News Detection Using NLP and Deep Learning', page_icon='📰', layout='wide')
st.title('Fake News Detection Using NLP and Deep Learning')
st.caption('Research prototype — calibrated probabilities with linear-model term contributions.')

# Sidebar: template CSV + model choice (active model)
with st.sidebar:
    st.subheader("Data templates & active model")
    # Template CSV (blank; label optional)
    template = pd.DataFrame({"text": [""], "label": [""]})
    st.download_button(
        "Download template CSV",
        data=template.to_csv(index=False),
        file_name="template_news.csv",
        mime="text/csv",
        help="Blank CSV with columns: text, label (optional; 0=Fake, 1=Real)."
    )

    # Choose active model (loaded by default; trained available after training)
    if st.session_state.trained_model is not None:
        use_opt = st.radio(
            "Active model for predictions",
            ["Loaded model", "Session-trained model"],
            index=1 if st.session_state.use_trained else 0
        )
        st.session_state.use_trained = (use_opt == "Session-trained model")
    else:
        st.radio("Active model for predictions", ["Loaded model"], index=0, key="active_model_disabled")

# Tabs: Single | Batch | Train (optional)
tab_single, tab_batch, tab_train = st.tabs(["Single input", "Batch (CSV)", "Train (optional)"])

# -------------------------
# Single input tab
# -------------------------
with tab_single:
    txt = st.text_area('Paste a news headline or article:', height=220, placeholder='Type or paste news text...')
    th = st.slider('Decision threshold for "Real"', 0.05, 0.95, 0.50, 0.01)
    if st.button('Analyze text', type="primary"):
        if not txt.strip():
            st.warning('Please enter some text.')
        else:
            pipe = get_active_model()
            clean = simple_clean(txt)
            if hasattr(pipe, "predict_proba"):
                p_real, p_fake, classes = map_probs(pipe, [clean])
                p_real, p_fake = float(p_real[0]), float(p_fake[0])
                label = 'Real (1)' if p_real >= th else 'Fake (0)'
                st.subheader(f'Result: {label}')
                st.write(f"**Confidence:** Real: {p_real*100:.1f}%  |  Fake: {p_fake*100:.1f}%  |  Threshold: {th:.2f}")
                st.progress(min(max(int(p_real*100), 0), 100), text='Real confidence')
                st.progress(min(max(int(p_fake*100), 0), 100), text='Fake confidence')
                st.caption('Confidence = calibrated model probability for this input (not overall accuracy).')
            else:
                yhat = pipe.predict([clean])[0]
                label = 'Real (1)' if int(yhat)==1 else 'Fake (0)'
                st.subheader(f'Result: {label}')
                st.caption('Classifier does not expose calibrated probabilities.')

            st.markdown('---')
            pos, neg = explain_terms(pipe, clean, top_k=8)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('**Terms pushing → Real**')
                if pos:
                    for t, s in pos: st.write(f"• {t} *(+{s:.3f})*")
                else:
                    st.caption('No strong terms.')
            with c2:
                st.markdown('**Terms pushing → Fake**')
                if neg:
                    for t, s in neg: st.write(f"• {t} *({s:.3f})*")
                else:
                    st.caption('No strong terms.')

# -------------------------
# Batch tab (predict-only on CSV)
# -------------------------
with tab_batch:
    st.markdown("Upload a CSV that contains a **`text`** column. If it also contains **`label`** (0=Fake, 1=Real), the app will report evaluation metrics.")
    colL, colR = st.columns([1,1])
    with colL:
        # Second template download here for convenience
        st.download_button("Download template CSV", data=pd.DataFrame({'text':[''], 'label':['']}).to_csv(index=False), file_name="template_news.csv", mime="text/csv")
    with colR:
        th_b = st.slider('Decision threshold for "Real" (batch)', 0.05, 0.95, 0.50, 0.01, key="th_batch")

    file = st.file_uploader("Upload CSV", type=["csv"], key="batch_uploader")
    if file:
        try:
            df = pd.read_csv(file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            df = None

        if df is not None:
            if 'text' not in df.columns:
                st.error("CSV must contain a 'text' column.")
            else:
                pipe = get_active_model()
                clean_series = df['text'].astype(str).map(simple_clean)
                if hasattr(pipe, "predict_proba"):
                    p_real, p_fake, classes = map_probs(pipe, clean_series.tolist())
                    df['p_real'] = p_real; df['p_fake'] = p_fake
                    df['pred'] = (df['p_real'] >= th_b).astype(int)
                else:
                    df['pred'] = pipe.predict(clean_series.tolist())
                    st.info("Active model does not provide calibrated probabilities; showing predicted labels only.")

                st.dataframe(df.head(50))
                st.download_button("Download predictions.csv", df.to_csv(index=False), "predictions.csv")

                # If labels present, print quick metrics
                if 'label' in df.columns:
                    try:
                        y_true = df['label'].astype(int).values
                        y_hat  = df['pred'].astype(int).values
                        acc = accuracy_score(y_true, y_hat)
                        f1  = f1_score(y_true, y_hat, average="macro")
                        st.write(f"**Batch metrics** — Acc: {acc:.4f} | Macro-F1: {f1:.4f}")
                        if 'p_real' in df.columns:
                            try:
                                auc = roc_auc_score(y_true, df['p_real'])
                                ap  = average_precision_score(y_true, df['p_real'])
                                st.caption(f"ROC-AUC: {auc:.3f} | PR-AUC: {ap:.3f}")
                            except Exception:
                                pass
                    except Exception:
                        st.info("`label` column was found but could not compute metrics. Ensure labels are 0/1.")

# -------------------------
# Train tab (optional)
# -------------------------
with tab_train:
    st.markdown("**Optional**: Train a new model on your own labeled CSV (`text`, `label` columns). You can then select this session-trained model as the active model for predictions.")
    st.info("Tip: For reliability, prefer **Calibrated Linear SVM (recommended)** with word n-grams. Use char n-grams for robustness to typos/clickbait.")

    colA, colB = st.columns([1,1])
    with colA:
        vec_choice = st.selectbox("Vectorizer", ["Word (1-2 n-grams)", "Character (3-5 n-grams)"])
    with colB:
        clf_choice = st.selectbox("Classifier", [
            "Calibrated Linear SVM (recommended)",
            "Linear SVM",
            "Logistic Regression",
            "Multinomial NB"
        ])

    train_file = st.file_uploader("Upload labeled CSV for training (columns: text, label)", type=["csv"], key="train_uploader")
    train_btn  = st.button("Train & evaluate model", type="primary")

    if train_btn:
        if not train_file:
            st.warning("Please upload a labeled CSV.")
        else:
            try:
                df = pd.read_csv(train_file)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                df = None

            if df is not None:
                if not {'text','label'}.issubset(set(df.columns)):
                    st.error("Training CSV must contain `text` and `label` columns.")
                else:
                    df = df.dropna(subset=['text','label'])
                    df['text']  = df['text'].astype(str)
                    df['label'] = df['label'].astype(int)
                    X = df['text'].map(simple_clean).tolist()
                    y = df['label'].values

                    vec_kwargs = TFIDF_WORD if "Word" in vec_choice else TFIDF_CHAR

                    if clf_choice.startswith("Calibrated"):
                        clf = CalibratedClassifierCV(LinearSVC(), method="sigmoid", cv=3)
                    elif clf_choice == "Linear SVM":
                        clf = LinearSVC()
                    elif clf_choice == "Logistic Regression":
                        clf = LogisticRegression(max_iter=2000)
                    else:
                        clf = MultinomialNB()

                    pipe = Pipeline([("tfidf", TfidfVectorizer(**vec_kwargs))])
                    if isinstance(clf, CalibratedClassifierCV):
                        pipe.steps.append(("cal", clf))
                    else:
                        pipe.steps.append(("clf", clf))

                    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
                    with st.spinner("Training..."):
                        pipe.fit(Xtr, ytr)

                    if hasattr(pipe, "predict_proba"):
                        p_real, _, _ = map_probs(pipe, Xte)
                        yhat = (p_real >= 0.5).astype(int)
                        acc = accuracy_score(yte, yhat)
                        f1  = f1_score(yte, yhat, average="macro")
                        try:
                            auc = roc_auc_score(yte, p_real); ap = average_precision_score(yte, p_real)
                            st.success(f"Eval — Acc: {acc:.4f} | Macro-F1: {f1:.4f} | ROC-AUC: {auc:.3f} | PR-AUC: {ap:.3f}")
                        except Exception:
                            st.success(f"Eval — Acc: {acc:.4f} | Macro-F1: {f1:.4f}")
                    else:
                        yhat = pipe.predict(Xte)
                        acc = accuracy_score(yte, yhat)
                        f1  = f1_score(yte, yhat, average="macro")
                        st.success(f"Eval — Acc: {acc:.4f} | Macro-F1: {f1:.4f} (no calibrated probabilities)")

                    st.session_state.trained_model = pipe
                    st.session_state.use_trained = True

                    buf = io.BytesIO()
                    joblib.dump(pipe, buf); buf.seek(0)
                    st.download_button("Download trained model (joblib)", buf, file_name="trained_model.joblib")

                    st.info("Your session-trained model is now selectable as the active model (see sidebar).")

st.markdown('---')
st.caption('Disclaimer: research prototype; not for high-stakes use.')
