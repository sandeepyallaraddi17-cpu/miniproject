import streamlit as st
import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, words
import mysql.connector
from rapidfuzz import process, fuzz
from datetime import datetime
from google import genai
import requests

for resource in ['punkt', 'punkt_tab', 'stopwords', 'words']:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource)


def get_connection():
    return mysql.connector.connect(host="localhost", user="root", password="", database="ai_reviews_db")


st.set_page_config(page_title="Amazon AI Review Partner", layout="wide", page_icon="🛒")

st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #fff8f0 0%, #ffffff 100%); padding: 18px; }
    .header { text-align:center; padding:12px; }
    .title { color:#FF9900; margin:4px 0 0 0; font-size:36px; }
    .subtitle { color:gray; margin:0 0 10px 0; }
    .card { background:#fff8e6; border-left:6px solid #FF9900; padding:14px; border-radius:10px; margin:10px 0; }
    .generate-btn { background-color:#FF9900; color:white; border-radius:8px; padding:8px 16px; font-weight:600; }
    .small { font-size:13px; color:#666; }
    </style>
    <div class="header">
      <img src="https://upload.wikimedia.org/wikipedia/commons/a/a9/Amazon_logo.svg" width="170">
      <div class="title">Amazon AI Review Partner</div>
      <div class="subtitle">Built by Amazon Services</div>
    </div>
""", unsafe_allow_html=True)

stop_words = set(stopwords.words('english'))
english_vocab = set(words.words())
TARGET_LANGUAGE_CODE = "en"
TARGET_LANGUAGE_NAME = "English"
PLACEHOLDER_KEY = "PASTE_YOUR_GEMINI_API_KEY_HERE"



def get_gemini_client(api_key):
    if api_key == PLACEHOLDER_KEY:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def check_key(api_key):
    if api_key == PLACEHOLDER_KEY or not api_key.strip():
        st.error(
            "🚨 Please replace the placeholder in the sidebar with a valid Gemini API Key to run any AI operations.")
        return False
    return True


def detect_language_with_gemini(client, text):
    prompt = f"""Analyze the following product review and determine its language using ONLY the ISO 639-1 two-letter code.
    Review: "{text[:100]}"
    """
    try:
        response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
        return response.text.lower().replace('"', '').replace("'", '').replace('.', '').replace(' ', '').strip()[:2]
    except Exception:
        return 'unknown'


def translate_review_with_gemini(client, text, target_lang_name):
    prompt = f"""Translate the following product review into {target_lang_name}. Maintain the original tone and sentiment. Respond ONLY with the translated text.
    Review: "{text}"
    """
    try:
        response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
        return response.text.strip()
    except Exception:
        return text


def translate_display_text(client, text, target_lang_name):
    if target_lang_name == "English":
        return text

    prompt = f"""Translate the following text into {target_lang_name}. Maintain the original meaning and tone. Respond ONLY with the translated text.
    Text to translate: "{text}"
    """
    try:
        response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
        return response.text.strip()
    except Exception:
        return f"Translation unavailable ({target_lang_name})"


def generate_reviews_with_gemini(client, prompt):
    try:
        response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
        return response.text.strip()
    except Exception as e:
        return f"❌ Generation Error: {e}"



def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words]
    return " ".join(tokens)


api_key_input = st.sidebar.text_input("Gemini API Key", value=PLACEHOLDER_KEY, type="password")
api_key = api_key_input.strip()

uploaded_file = st.sidebar.file_uploader("Upload CSV with reviews and product IDs", type="csv")
manual_product_name = st.sidebar.text_input("Manual Product Name (optional)")
manual_product_id = st.sidebar.text_input("Manual Product ID (optional)")

st.sidebar.markdown("---")
TRANSLATION_LANGUAGES = {
    "English": "English",
    "Hindi (हिंदी)": "Hindi",
    "Tamil (தமிழ்)": "Tamil",
    "Kannada (ಕನ್ನಡ)": "Kannada",
    "Telugu (తెలుగు)": "Telugu",
    "Bengali (বাংলা)": "Bengali",
    "Marathi (मराठी)": "Marathi",
    "Spanish": "Spanish",
    "French": "French",
    "German": "German",
    "Japanese": "Japanese",
    "Chinese (Simplified)": "Chinese"
}
target_display_lang_name = st.sidebar.selectbox(
    "Translate AI Reviews To:",
    options=list(TRANSLATION_LANGUAGES.keys()),
    index=0
)
selected_target_lang = TRANSLATION_LANGUAGES[target_display_lang_name]

gemini_client = get_gemini_client(api_key)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload & Process Reviews")

    if uploaded_file:
        df_csv = pd.read_csv(uploaded_file)

        review_col = df_csv.columns[0]
        pid_col = df_csv.columns[1] if len(df_csv.columns) >= 2 else None

        preview_df = df_csv[[review_col]].rename(columns={review_col: "Review"})
        preview_df["Product ID"] = df_csv[pid_col].astype(str) if pid_col is not None else "(missing)"

        st.dataframe(preview_df.head(2), use_container_width=True)

        if st.button(f"Process CSV Reviews (Translate to {TARGET_LANGUAGE_NAME})"):
            if not check_key(api_key) or not gemini_client:
                st.stop()  # CORRECTED: Use st.stop() instead of return
            else:
                with st.spinner(f"Translating reviews to {TARGET_LANGUAGE_NAME} in the backend..."):

                    df_csv['review_to_process'] = df_csv[review_col].astype(str)

                    df_csv['detected_lang'] = df_csv['review_to_process'].apply(
                        lambda x: detect_language_with_gemini(gemini_client, x))

                    for index, row in df_csv.iterrows():
                        if row['detected_lang'] != TARGET_LANGUAGE_CODE and row['detected_lang'] != 'unknown':
                            translated_text = translate_review_with_gemini(
                                gemini_client,
                                row['review_to_process'],
                                TARGET_LANGUAGE_NAME
                            )
                            df_csv.loc[index, review_col] = translated_text

                        df_csv.loc[index, 'cleaned_review'] = preprocess(df_csv.loc[index, review_col])

                    st.success(
                        f"Successfully translated and cleaned reviews in the backend. They are ready for analysis and storage.")
                    st.markdown("---")
                    st.info("All CSV reviews are now internally in English for consistent analysis.")

        product_ids = preview_df["Product ID"].astype(str).unique().tolist()
        chosen_product_id = st.selectbox("Choose Product ID for AI generation", options=product_ids)
    else:
        st.info("Upload a CSV file that contains review text and product ID.")
        df_csv = None
        chosen_product_id = None

with col2:
    st.subheader("Generate Reviews")
    product_name_field = manual_product_name.strip()
    if uploaded_file and not product_name_field:
        product_name_field = st.text_input("Product Name (enter or edit)", value="")
    else:
        product_name_field = st.text_input("Product Name", value=product_name_field)

    if st.button("Generate & Save Reviews", key="generate"):


        product_name_field_lower = product_name_field.strip().lower()
        words = product_name_field.strip().split()

        if not product_name_field_lower:
            st.warning("❌ Error: The Product Name field cannot be empty. Please enter a specific brand and product.")
            st.stop()

        if len(words) < 2:
            st.warning(
                "❌ Error: Please enter a specific product name that includes a brand AND a model/descriptor (e.g., 'IQOO Neo 7 Pro').")
            st.stop()

        # 3. Check for overly generic terms or common product types (even if multi-word, like 'Samsung Phone')
        generic_product_types = ["machine", "laptop", "phone", "product", "tablet", "tv", "monitor", "watch", "camera",
                                 "a machine", "sandeep"]

        if product_name_field_lower in generic_product_types or any(
                term in product_name_field_lower.split() for term in generic_product_types):
            st.warning(
                f"❌ Error: The input is too generic. Please specify a brand AND a specific model number (e.g., 'IQOO Neo 7 Pro').")
            st.stop()

        else:
            pid_to_use = chosen_product_id if chosen_product_id else (
                manual_product_id.strip() if manual_product_id.strip() else None)
            if not pid_to_use:
                st.warning("Provide or select a Product ID.")
            elif not check_key(api_key) or not gemini_client:
                st.stop()
            else:

                prompt = f"""
                Produce exactly three distinct realistic customer reviews for the product named "{product_name_field}". 
                Crucially, ensure each review mentions the brand and is highly specific to a named product, not a generic item. Each review should be 2-3 sentences, natural human tone, include pros and cons where appropriate. 
                Output only the reviews labeled exactly as:\nReview 1: "..." \nReview 2: "..." \nReview 3: "..." \nDo not add any extra text.
                """

                with st.spinner("Generating reviews..."):
                    generated = generate_reviews_with_gemini(gemini_client, prompt)

                if generated.startswith("❌"):
                    st.error(generated)
                else:
                    reviews_found = re.findall(r'Review\s*\d+\s*:\s*"(.*?)"', generated, flags=re.S)
                    if not reviews_found:
                        parts = re.split(r'\n\s*\n', generated)
                        reviews_found = [p.strip().strip('"') for p in parts if p.strip()][:3]

                    st.markdown("<div class='card'><b>Generated Reviews</b></div>", unsafe_allow_html=True)
                    for i, rev in enumerate(reviews_found[:3], start=1):

                        display_rev = rev
                        if selected_target_lang != "English" and gemini_client:
                            display_rev = translate_display_text(gemini_client, rev, selected_target_lang)

                        st.markdown(
                            f"<div class='card'><b>Review {i} (in {target_display_lang_name}):</b><div style='margin-top:6px'>{display_rev}</div></div>",
                            unsafe_allow_html=True
                        )

                    try:
                        conn = get_connection()
                        cursor = conn.cursor()
                        now = datetime.now()
                        for rev in reviews_found[:3]:
                            # Save the original English generated text
                            cursor.execute(
                                "INSERT INTO ai_reviews (product_id, product_name, ai_reviews, date_created) VALUES (%s, %s, %s, %s)",
                                (str(pid_to_use), product_name_field, rev, now))
                        conn.commit()
                        cursor.close()
                        conn.close()
                        st.success("Saved generated reviews to database.")
                    except Exception as e:
                        st.error(f"Database error: {e}")

st.markdown("---")
st.subheader("Search Stored Reviews")

search_term = st.text_input("Enter Product Name or Product ID to search")

if st.button("Search", key="search_btn"):
    try:
        conn = get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT DISTINCT product_name FROM ai_reviews")
        product_list = [r["product_name"] for r in cursor.fetchall()]
        matched = None

        if search_term and product_list:
            exact_matches = [p for p in product_list if p.lower() == search_term.lower()]
            if exact_matches:
                matched = exact_matches[0]
                st.info(f"Showing exact results for: {matched}")
            else:
                partial_matches = [p for p in product_list if search_term.lower() in p.lower()]
                if partial_matches:
                    matched = partial_matches[0]
                    st.info(f"Showing partial match results for: {matched}")
                else:
                    best = process.extractOne(search_term, product_list, scorer=fuzz.token_sort_ratio)
                    if best and best[1] >= 90:
                        matched = best[0]
                        st.info(f"Showing similar results for: {matched} (matched {best[1]}%)")

        if matched:
            q = "SELECT * FROM ai_reviews WHERE LOWER(product_name) = LOWER(%s) OR LOWER(product_id) = LOWER(%s) ORDER BY date_created DESC"
            params = (matched, search_term)
        else:
            q = "SELECT * FROM ai_reviews WHERE LOWER(product_name) LIKE LOWER(%s) OR LOWER(product_id) LIKE LOWER(%s) ORDER BY date_created DESC"
            params = (f"%{search_term}%", f"%{search_term}%")

        df_res = pd.read_sql(q, conn, params=params)
        conn.close()

        if not df_res.empty:
            for _, row in df_res.iterrows():

                review_text = row['ai_reviews']
                if selected_target_lang != "English" and gemini_client:
                    review_text = translate_display_text(gemini_client, review_text, selected_target_lang)

                st.markdown(
                    f"<div class='card'><b>{row['product_name']}</b><br>{review_text}<br><small class='small'>🆔 {row['product_id']}  |  {row['date_created']}</small></div>",
                    unsafe_allow_html=True)
        else:
            st.info("No reviews found for your search term.")
    except Exception as e:
        st.error(f"Error fetching reviews: {e}")
st.markdown("""
<hr style="border:1px solid #eee;">
<p style='text-align:center; font-size:13px; color:gray;'>Powered by <b>Amazon Services</b> | Built with Streamlit, Gemini API & MySQL</p>
""", unsafe_allow_html=True)
