import streamlit as st
import pickle
import pandas as pd
from io import StringIO

# Load the saved models
@st.cache_resource
def load_models():
    with open('count_vectorizer.pkl', 'rb') as f:
        cv = pickle.load(f)
    with open('tfidf_transformers.pkl', 'rb') as f:
        tfidf_transformer = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    return cv, tfidf_transformer, feature_names

def extract_keywords(text, cv, tfidf_transformer, feature_names, nToken=10):
    """Extract keywords from text using TF-IDF"""
    docs_vector_num = tfidf_transformer.transform(cv.transform([text]))
    docs_vector_num = docs_vector_num.tocoo()
    tuples = zip(docs_vector_num.col, docs_vector_num.data)
    sorted_tuples = sorted(tuples, key=lambda x: (x[1], x[0]), reverse=True)

    result = {}
    for idx, score in sorted_tuples[:nToken]:
        result[feature_names[idx]] = round(score, 3)
    
    return result

def main():
    st.title("🔍 Keyword Extraction App")
    st.write("Extract the most important and repeated words from your text using TF-IDF")
    
    # Load models
    try:
        cv, tfidf_transformer, feature_names = load_models()
        st.success("✅ Models loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        return
    
    # Sidebar for settings
    st.sidebar.header("Settings")
    num_keywords = st.sidebar.slider("Number of keywords to extract", 5, 50, 10)
    
    # Input options
    st.header("📝 Input Options")
    
    input_method = st.radio("Choose input method:", ["Text Input", "File Upload"])
    
    text_to_analyze = ""
    
    if input_method == "Text Input":
        text_to_analyze = st.text_area(
            "Enter your text here:",
            height=200,
            placeholder="Type or paste your text here..."
        )
    
    else:  # File Upload
        uploaded_file = st.file_uploader(
            "Choose a text file",
            type=['txt', 'csv', 'pdf'],
            help="Upload a .txt file or .csv file or a .pdf file"
        )
        
        if uploaded_file is not None:
            try:
                if uploaded_file.type == "text/plain":
                    text_to_analyze = str(uploaded_file.read(), "utf-8")
                elif uploaded_file.type == "text/csv":
                    df = pd.read_csv(uploaded_file)
                    st.write("CSV Preview:")
                    st.dataframe(df.head())
                    
                    # Let user select column for analysis
                    text_column = st.selectbox("Select column to analyze:", df.columns)
                    if text_column:
                        text_to_analyze = " ".join(df[text_column].astype(str).tolist())
                
                st.success(f"✅ File uploaded successfully! ({len(text_to_analyze)} characters)")
                
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
    
    # Analysis section
    if text_to_analyze.strip():
        st.header("🎯 Keyword Analysis")
        
        if st.button("Extract Keywords", type="primary"):
            with st.spinner("Extracting keywords..."):
                try:
                    keywords = extract_keywords(
                        text_to_analyze, 
                        cv, 
                        tfidf_transformer, 
                        feature_names, 
                        num_keywords
                    )
                    
                    if keywords:
                        st.success(f"✅ Extracted {len(keywords)} keywords!")
                        
                        # Display results in columns
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📊 Keywords Table")
                            df_keywords = pd.DataFrame(
                                list(keywords.items()), 
                                columns=['Keyword', 'TF-IDF Score']
                            )
                            st.dataframe(df_keywords, use_container_width=True)
                        
                        with col2:
                            st.subheader("📈 Top Keywords Chart")
                            st.bar_chart(df_keywords.set_index('Keyword')['TF-IDF Score'])
                        
                        # Download option
                        csv = df_keywords.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Keywords as CSV",
                            data=csv,
                            file_name="extracted_keywords.csv",
                            mime="text/csv"
                        )
                        
                    else:
                        st.warning("⚠️ No keywords found. Try with different text.")
                        
                except Exception as e:
                    st.error(f"❌ Error during keyword extraction: {str(e)}")
    
    else:
        st.info("👆 Please enter text or upload a file to begin keyword extraction.")
    
    # Footer
    st.markdown("---")
    st.markdown("*Built with Streamlit • TF-IDF Keyword Extraction*")

if __name__ == "__main__":
    main()