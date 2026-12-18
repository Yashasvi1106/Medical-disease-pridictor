import streamlit as st
from chunker import get_chunks
from disease_predictor import predict_category

st.set_page_config(page_title="Medical Text Processing", page_icon="🩺")
st.title("Medical Text Processing")
st.caption("Phrase Chunking and ML-Based Text Classification")

text = st.text_area("Enter medical text", height=160,
                    placeholder="Enter a sentence or short medical note...")

chunk_tab, disease_tab = st.tabs(["Phrase Chunking", "Disease Classification"])

with chunk_tab:
    st.subheader("Phrase Chunking")
    if st.button("Analyze chunks"):
        if not text.strip():
            st.warning("Please enter text first.")
        else:
            try:
                st.text_area("Chunking output", get_chunks(text), height=280)
            except Exception as e:
                st.error(f"Chunking error: {e}")

with disease_tab:
    st.subheader("ML-Based Disease Classification")
    st.write("Predicts an example text category using the included demonstration dataset.")
    if st.button("Classify text"):
        if not text.strip():
            st.warning("Please enter text first.")
        else:
            try:
                st.success("Predicted educational category: " + predict_category(text))
                st.caption("Educational demonstration only. Not a medical diagnosis.")
            except FileNotFoundError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Classification error: {e}")

st.divider()
st.caption("Educational project only • Not for clinical use")
