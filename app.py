import streamlit as st
import os
import time
import random
import base64
import pandas as pd
import altair as alt
from datetime import datetime
from dotenv import load_dotenv

# ================== IMPORT CUSTOM MODULES ==================
from modules.database import authenticate_user, register_user, update_user_stat, delete_flashcard
from modules.rag_engine import process_pdf, query_ai, answer_pdf_question
from modules.algorithms import generate_roadmap_code, generate_quiz_json, generate_flashcards_json

# ================== 1. INITIALIZATION & CONFIG ==================
st.set_page_config(
    page_title="AI Study Buddy",
    page_icon="assets/sb.jpeg",
    layout="wide",
    initial_sidebar_state="expanded"
)
load_dotenv()

# Initialize Session State
if "user" not in st.session_state: st.session_state.user = None
if "pdf_processed" not in st.session_state: st.session_state.pdf_processed = False
if "chat_hist" not in st.session_state: st.session_state.chat_hist = []
if "roadmap" not in st.session_state: st.session_state.roadmap = None
if "current_pdf_name" not in st.session_state: st.session_state.current_pdf_name = None
if "show_signup" not in st.session_state: st.session_state.show_signup = False
if "login_error" not in st.session_state: st.session_state.login_error = None

# Initialize quiz state variables
if "quiz_data" not in st.session_state: st.session_state.quiz_data = None
if "quiz_type" not in st.session_state: st.session_state.quiz_type = "MCQ"
if "quiz_id" not in st.session_state: st.session_state.quiz_id = 0
if "quiz_score" not in st.session_state: st.session_state.quiz_score = 0
if "quiz_topic" not in st.session_state: st.session_state.quiz_topic = ""

# ================== 2. GLOBAL HELPERS & STYLING ==================

def get_base64_image(image_path):
    """Convert image to base64 for HTML embedding."""
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return None

def reset_background_style():
    """Forces the background to be plain dark for the dashboard pages."""
    st.markdown("""
        <style>
            .stApp {
                background-image: none !important;
                background-color: #0e1117 !important;
            }
            [data-testid="stSidebar"] { display: block !important; }
        </style>
    """, unsafe_allow_html=True)

# Apply General Dark Theme Styling & HIDE PROCESSING WIDGETS
st.markdown("""
<style>
    /* 1. Hide the "Running..." Status Widget */
    div[data-testid="stStatusWidget"] {
        visibility: hidden;
        height: 0%;
        position: fixed;
    }

    /* 2. Dark Theme Background */
    .stApp { background-color: #0e1117; color: #fafafa; }
    
    /* 3. Input Fields */
    .stTextInput>div>div>input, .stSelectbox>div>div>div, .stTextArea>div>div>textarea {
        background-color: #1c1d26; 
        color: white; 
        border: 1px solid #414449; 
        border-radius: 12px;
        padding: 10px;
    }
    
    /* 4. Sidebar Styling */
    section[data-testid="stSidebar"] { 
        background-color: #1c1d26; 
    }
    
    /* --- SIDEBAR BUTTON STYLING (SIMPLE RED LINE BORDER) --- */
    /* Default State: Transparent with simple Gray border */
    section[data-testid="stSidebar"] div[data-testid="stButton"] button {
        background-color: transparent !important;
        border: 1px solid #414449 !important; /* Subtle Gray Border */
        color: #E0E0E0 !important;
        border-radius: 8px !important;
        transition: all 0.2s ease-in-out !important;
        font-weight: 500 !important;
    }
    
    /* Hover State: Red Border only, No Fill */
    section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
        border: 1px solid #ff4b4b !important; /* Streamlit Red Border */
        color: #ff4b4b !important;            /* Red Text */
        background-color: transparent !important; /* No Dark Fill */
        box-shadow: none !important;          /* No Glow */
    }

    /* User Profile Box */
    .sidebar-user { 
        text-align: center; padding: 15px; margin-bottom: 20px; 
        background-color: #262730; border-radius: 10px; border: 1px solid #414449;
    }
    .sidebar-user h3 { color: white; margin: 0; font-size: 18px; }
    
    /* 5. Flashcard Specific */
    .flashcard-box {
        padding: 20px; border-radius: 10px; margin-bottom: 10px; height: 180px;
        background-color: #ffffff; color: #1e1e1e; overflow-y: auto; 
        display: flex; flex-direction: column; justify-content: center; text-align: center;
    }
    .flashcard-title { font-weight: bold; font-size: 18px; margin-bottom: 5px; color: #333; }
</style>
""", unsafe_allow_html=True)

# ================== 3. UI PAGES ==================

def login_page():
    st.markdown("""
    <style>
    .stApp {
        background-image: url("https://images.unsplash.com/photo-1534796636912-3b95b3ab5980?auto=format&fit=crop&w=2072&q=80");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }
    [data-testid="stSidebar"] { display: none !important; }

    /* Gradient Login Button */
    div[data-testid="stButton"] > button {
        width: 100%;
        background: linear-gradient(90deg, #A970FF 0%, #8A4FFF 100%) !important;
        color: white !important;
        border: none !important;
        height: 45px;
        font-size: 16px;
        font-weight: bold;
        border-radius: 12px;
        margin-top: 5px;
    }
    div[data-testid="stButton"] > button:hover {
        opacity: 0.9;
        box-shadow: 0 0 10px rgba(169, 112, 255, 0.5);
    }
    
    .error-box {
        background-color: rgba(255, 75, 75, 0.15);
        border: 1px solid #ff4b4b;
        color: #ff4b4b;
        padding: 10px;
        border-radius: 8px;
        text-align: center;
        margin-top: 15px;
        font-size: 14px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])

    with c2:
        img_b64 = get_base64_image("assets/images.png")
        if img_b64:
            st.markdown(f"""
                <div style="display: flex; align-items: center; justify-content: center; margin-bottom: 20px;">
                    <img src="data:image/png;base64,{img_b64}" width="60" style="margin-right: 15px;">
                    <h1 style="margin: 0; font-size: 36px; font-weight: 800; text-shadow: 0 0 10px rgba(0,0,0,0.5);">
                        StudyBuddy<span style="color: #A970FF;">AI</span>
                    </h1>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("<h1 style='text-align: center; text-shadow: 0 0 10px black;'>StudyBuddy<span style='color: #A970FF;'>AI</span></h1>", unsafe_allow_html=True)

        if not st.session_state.show_signup:
            # === LOGIN FORM ===
            st.markdown("<h2 style='text-align: center; margin-bottom: 5px; text-shadow: 0 0 10px black;'>Welcome Back!</h2>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center; color: #ddd; margin-top: 0; text-shadow: 0 0 10px black;'>Please login to continue your session</p>", unsafe_allow_html=True)
            
            email = st.text_input("Username / Email", key="l_email", placeholder="Enter your username")
            pwd = st.text_input("Password", type="password", key="l_pwd", placeholder="Enter your password")
            
            if st.button("LOGIN", use_container_width=True):
                user = authenticate_user(email, pwd)
                if user:
                    st.session_state.user = user
                    st.session_state.login_error = None
                    st.rerun()
                else:
                    st.session_state.login_error = "Invalid username or password."
            
            if st.session_state.login_error:
                st.markdown(f'<div class="error-box">{st.session_state.login_error}</div>', unsafe_allow_html=True)

            st.markdown("<div style='text-align: center; color: #ccc; margin-top: 25px; margin-bottom: 5px;'>Don't have an account?</div>", unsafe_allow_html=True)
            _, c_btn, _ = st.columns([1.5, 1, 1.5])
            with c_btn:
                if st.button("Sign Up", key="goto_register", use_container_width=True):
                    st.session_state.show_signup = True
                    st.session_state.login_error = None
                    st.rerun()
        else:
            # === REGISTER FORM ===
            st.markdown("<h2 style='text-align: center; margin-bottom: 5px; text-shadow: 0 0 10px black;'>Create Account</h2>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center; color: #ddd; margin-top: 0; text-shadow: 0 0 10px black;'>Join the AI Study Buddy community</p>", unsafe_allow_html=True)
            
            new_user = st.text_input("Username", key="r_user", placeholder="Choose a username")
            new_email = st.text_input("Email", key="r_email", placeholder="Enter your email")
            new_pwd = st.text_input("Password", type="password", key="r_pwd", placeholder="Create a password")
            
            if st.button("REGISTER", use_container_width=True):
                if new_user and new_email and new_pwd:
                    success, msg = register_user(new_email, new_pwd, new_user)
                    if success: 
                        st.success("Account created! Redirecting...")
                        time.sleep(1)
                        st.session_state.show_signup = False
                        st.session_state.login_error = None
                        st.rerun()
                    else: 
                        st.session_state.login_error = msg
                else:
                    st.session_state.login_error = "Please fill in all fields."
            
            if st.session_state.login_error:
                st.markdown(f'<div class="error-box">{st.session_state.login_error}</div>', unsafe_allow_html=True)
            
            st.markdown("<div style='text-align: center; color: #ccc; margin-top: 25px; margin-bottom: 5px;'>Already have an account?</div>", unsafe_allow_html=True)
            _, c_btn, _ = st.columns([1.5, 1, 1.5])
            with c_btn:
                if st.button("Log In", key="goto_login", use_container_width=True):
                    st.session_state.show_signup = False
                    st.session_state.login_error = None
                    st.rerun()

def dashboard_page():
    reset_background_style()
    st.markdown(f"### Welcome back, {st.session_state.user['username']}!")
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Score", st.session_state.user.get('score', 0))
    m2.metric("PDFs Uploaded", st.session_state.user.get('pdfs_uploaded', 0))
    m3.metric("Study Streak", "🔥 3 Days")
    
    st.markdown("---")
    
    c_left, c_right = st.columns([1, 1.5], gap="medium")
    
    with c_left:
        with st.container():
            st.markdown("#### 📂 Upload & Visualize")
            file = st.file_uploader("Upload Notes (PDF)", type="pdf")
            
            if file:
                if st.session_state.current_pdf_name != file.name:
                    with st.spinner("Processing New PDF..."):
                        store, txt = process_pdf(file)
                        if store is None:
                            st.toast(txt, icon="❌") 
                        else:
                            st.session_state.vector_store = store
                            st.session_state.pdf_context = txt
                            st.session_state.current_pdf_name = file.name
                            update_user_stat(st.session_state.user['email'], "pdfs_uploaded", 1, "add")
                            
                            # --- LOG PDF UPLOAD ---
                            log_entry = {"file": file.name, "date": datetime.now().strftime("%Y-%m-%d")}
                            update_user_stat(st.session_state.user['email'], "pdf_history", log_entry, "append")
                            if "pdf_history" not in st.session_state.user: st.session_state.user["pdf_history"] = []
                            st.session_state.user["pdf_history"].append(log_entry)
                            
                            st.toast(f"Loaded: {file.name}", icon="✅")
            
            st.markdown("#### 📝 Smart Summary")
            if st.button("Summarize PDF", use_container_width=True):
                if "pdf_context" in st.session_state and st.session_state.pdf_context:
                    with st.spinner("Summarizing..."):
                        prompt = "Summarize this document in 5 clear, concise bullet points. Focus ONLY on the provided text."
                        res = query_ai(prompt, st.session_state.pdf_context, "Ask PDF")
                        st.info(res)
                else: st.toast("Please upload a PDF first.", icon="⚠️")
                
            st.markdown("#### 🗺️ Roadmap Generator")
            col_r1, col_r2 = st.columns([2, 1])
            with col_r1:
                topic = st.text_input("Enter Topic for Roadmap")
            with col_r2:
                level = st.selectbox("Depth", ["Easy", "Medium", "Hard"], label_visibility="visible")
                
            if st.button("Generate Roadmap", use_container_width=True):
                if topic:
                    with st.spinner(f"Building {level} Roadmap..."):
                        code = generate_roadmap_code(topic, level)
                        if code: 
                            st.session_state.roadmap = code
                            # --- LOG ROADMAP GENERATION ---
                            log_entry = {"topic": topic, "level": level, "date": datetime.now().strftime("%Y-%m-%d")}
                            update_user_stat(st.session_state.user['email'], "roadmap_history", log_entry, "append")
                            if "roadmap_history" not in st.session_state.user: st.session_state.user["roadmap_history"] = []
                            st.session_state.user["roadmap_history"].append(log_entry)
    
    with c_right:
        if "roadmap" in st.session_state and st.session_state.roadmap:
            with st.expander("🗺️ Generated Roadmap", expanded=True):
                st.graphviz_chart(st.session_state.roadmap, use_container_width=True)
                if st.button("Close Roadmap"): 
                    st.session_state.roadmap = None
                    st.rerun()

        with st.container():
            c_head, c_mode = st.columns([2, 1])
            c_head.markdown("#### 🤖 Expert Solutions")
            
            mode = st.radio("Mode", ["General", "Ask PDF"], horizontal=True, label_visibility="collapsed")
            difficulty = c_mode.selectbox("Difficulty", ["Easy", "Medium", "Hard"], label_visibility="collapsed")
            
            chat_box = st.container(height=400)
            
            for msg in st.session_state.chat_hist:
                chat_box.chat_message(msg["role"]).write(msg["content"])
                
            if prompt := st.chat_input("Ask a question..."):
                st.session_state.chat_hist.append({"role": "user", "content": prompt})
                chat_box.chat_message("user").write(prompt)
                
                with st.spinner("Thinking..."):
                    if mode == "Ask PDF":
                        # Guard: make sure a PDF has been uploaded first.
                        if "vector_store" not in st.session_state:
                            ans = "⚠️ Please upload a PDF first to use Ask PDF mode."
                        else:
                            # RAG path: retrieve relevant chunks, then generate.
                            ans = answer_pdf_question(
                                prompt,
                                st.session_state.vector_store,
                                difficulty
                            )
                    else:
                        # General mode: no document, LLM answers from training.
                        ans = query_ai(prompt, "", "General", difficulty)
                    
                st.session_state.chat_hist.append({"role": "assistant", "content": ans})
                chat_box.chat_message("assistant").write(ans)

def flashcards_page():
    reset_background_style()
    st.markdown("## 🗂️ Flashcards")
    
    with st.container():
        c1, c2 = st.columns(2)
        term = c1.text_input("Term")
        defn = c2.text_input("Definition")
        
        b1, b2 = st.columns([1, 1])
        if b1.button("Add Manually", use_container_width=True):
            if term and defn:
                card = {"term": term, "def": defn, "color": "#E6F4FF"}
                update_user_stat(st.session_state.user['email'], "flashcards", card, "append")
                st.toast("Flashcard Added!", icon="✅")
                time.sleep(0.5)
                st.rerun()
        
        if b2.button("✨ Auto-Generate from PDF", use_container_width=True):
            if "vector_store" not in st.session_state:
                st.toast("Upload PDF in Home first.", icon="⚠️")
            else:
                with st.spinner("Generating..."):
                    # RAG path: retrieve_chunks() is called inside generate_flashcards_json()
                    new_cards = generate_flashcards_json(st.session_state.vector_store)
                    for c in new_cards:
                        c["color"] = random.choice(["#FFF4E6", "#E6F4FF", "#F4E6FF"])
                        update_user_stat(st.session_state.user['email'], "flashcards", c, "append")
                    st.toast(f"Generated {len(new_cards)} cards!", icon="🎉")
                    time.sleep(1)
                    st.rerun()

    st.markdown("### Your Deck")
    cards = st.session_state.user.get("flashcards", [])
    
    if not cards:
        st.info("No cards yet.")
    else:
        cols = st.columns(3)
        for i, card in enumerate(cards):
            col = cols[i % 3]
            with col:
                st.markdown(f"""
                <div class="flashcard-box" style="background-color: {card.get('color', '#fff')};">
                    <div class="flashcard-title">{card['term']}</div>
                    <div class="flashcard-text">{card['def']}</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("🗑️", key=f"del_{i}"):
                    delete_flashcard(st.session_state.user['email'], i)
                    st.rerun()

def quiz_page():
    reset_background_style()
    st.markdown("## ✅ Practice Tests & Grading")
    
    c_conf, c_quiz = st.columns([1, 2], gap="large")
    
    with c_conf:
        with st.container():
            st.markdown("### Quiz Configuration")
            topic = st.text_input("Enter Topic", placeholder="e.g. Photosynthesis")
            source = st.radio("Source", ["General Knowledge", "From Uploaded PDF"])
            q_type = st.radio("Question Type", ["MCQ", "Theory"])
            num = st.slider("Number of Questions", 1, 10, 3)
            
            if st.button("Generate Quiz", type="primary", use_container_width=True):
                vs = st.session_state.get("vector_store", None) if source == "From Uploaded PDF" else None
                if source == "From Uploaded PDF" and vs is None:
                    st.toast("Upload PDF first!", icon="⚠️")
                else:
                    with st.spinner("Creating Quiz..."):
                        # RAG path: retrieve_chunks() is called inside generate_quiz_json()
                        data = generate_quiz_json(topic, num, q_type, vs)
                        if data:
                            st.session_state.quiz_data = data
                            st.session_state.quiz_topic = topic
                            st.session_state.quiz_type = q_type 
                            st.session_state.quiz_id = str(time.time())
                            st.session_state.quiz_score = 0
                            st.rerun()
    
    with c_quiz:
        if "quiz_data" in st.session_state and st.session_state.quiz_data:
            with st.container():
                st.markdown(f"### 📝 {st.session_state.quiz_type} Quiz")
                with st.form("quiz_form"):
                    score = 0
                    for i, q in enumerate(st.session_state.quiz_data):
                        st.write(f"**Q{i+1}. {q['q']}**")
                        
                        if st.session_state.quiz_type == "MCQ":
                            ans = st.radio("Choose", q.get('opts', []), key=f"{st.session_state.quiz_id}_{i}", index=None)
                            if ans == q.get('a'): score += 1
                        else:
                            st.text_area("Your Answer:", key=f"{st.session_state.quiz_id}_{i}")
                            with st.expander("Show Answer"):
                                st.info(q.get('a'))
                                
                        st.markdown("---")
                    
                    if st.form_submit_button("Submit Quiz", type="primary"):
                        if st.session_state.quiz_type == "MCQ":
                            st.balloons()
                            st.toast(f"Score: {score}/{len(st.session_state.quiz_data)}", icon="🏆")
                            st.success(f"You scored: {score}/{len(st.session_state.quiz_data)}")
                            
                            record = {
                                "date": str(datetime.now().date()), 
                                "score": score, 
                                "total": len(st.session_state.quiz_data),
                                "topic": st.session_state.get("quiz_topic", "General")
                            }
                            update_user_stat(st.session_state.user['email'], "quiz_history", record, "append")
                            update_user_stat(st.session_state.user['email'], "score", score * 10, "add")
                        else:
                            st.info("Theory quiz completed! Self-evaluate using the model answers.")

def analytics_page():
    reset_background_style()
    st.markdown("## 📈 Learning Analytics")
    
    history = st.session_state.user.get("quiz_history", [])
    flashcards = st.session_state.user.get("flashcards", [])
    
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.metric("Total Quizzes", len(history))
    with c2:
        with st.container(border=True):
            avg_pct = 0
            if history:
                percentages = [(x['score'] / x['total']) * 100 for x in history if x['total'] > 0]
                if percentages: avg_pct = sum(percentages) / len(percentages)
            st.metric("Avg. Quiz Score", f"{avg_pct:.1f}%")
    with c3:
        with st.container(border=True):
            st.metric("Flashcards Created", len(flashcards))

    st.markdown("### 📊 Performance Trend")
    if history:
        with st.container(border=True):
            df = pd.DataFrame(history)
            
            if 'topic' not in df.columns: df['topic'] = "General"
            df['topic'] = df['topic'].fillna("General")
            
            df['percentage'] = (df['score'] / df['total']) * 100
            
            chart = alt.Chart(df).mark_area(
                line={'color':'#ff4b4b'},
                color=alt.Gradient(
                    gradient='linear',
                    stops=[alt.GradientStop(color='#ff4b4b', offset=0),
                           alt.GradientStop(color='rgba(255, 75, 75, 0)', offset=1)],
                    x1=1, x2=1, y1=1, y2=0
                )
            ).encode(
                x=alt.X('date:T', axis=alt.Axis(format='%b %d', title='Date')),
                y=alt.Y('percentage:Q', axis=alt.Axis(title='Score (%)')),
                tooltip=['date', 'topic', 'score', 'total']
            ).properties(height=300)
            
            st.altair_chart(chart, use_container_width=True)
            
        st.markdown("### 🕒 Recent Activity")
        recent_df = pd.DataFrame(history[::-1][:5]) 
        if 'topic' not in recent_df.columns: recent_df['topic'] = "General"
        recent_df['topic'] = recent_df['topic'].fillna("General")
        
        st.dataframe(
            recent_df[['date', 'topic', 'score', 'total']], 
            hide_index=True, 
            use_container_width=True
        )
    else:
        st.info("Take some quizzes to see your progress chart!")

def history_page():
    reset_background_style()
    st.markdown("## 📜 Comprehensive History")
    
    tab1, tab2, tab3 = st.tabs(["📝 Quiz History", "🗂️ Flashcard Collection", "🏠 Home Activity"])
    
    # --- TAB 1: QUIZ HISTORY ---
    with tab1:
        history = st.session_state.user.get("quiz_history", [])
        if not history:
            st.info("No quiz history found.")
        else:
            history_rev = history[::-1]
            for item in history_rev:
                with st.container(border=True):
                    c1, c2, c3 = st.columns([2, 1, 1])
                    with c1:
                        st.markdown(f"**Topic:** {item.get('topic', 'General')}")
                        st.caption(f"📅 {item.get('date', 'Unknown')}")
                    with c2:
                        st.metric("Score", f"{item.get('score', 0)} / {item.get('total', 0)}")
                    with c3:
                        pct = (item.get('score', 0) / item.get('total', 1)) * 100
                        st.metric("Percentage", f"{pct:.1f}%")

    # --- TAB 2: FLASHCARD HISTORY ---
    with tab2:
        cards = st.session_state.user.get("flashcards", [])
        st.metric("Total Flashcards Created", len(cards))
        st.markdown("---")
        if cards:
            # Create a simple list of cards to show history of creation
            df = pd.DataFrame(cards)
            # Displaying 'term' effectively shows 'Title' of created cards
            st.dataframe(
                df[['term']], 
                use_container_width=True, 
                hide_index=True, 
                column_config={"term": "Flashcard Title"}
            )
        else:
            st.info("No flashcards created yet.")

    # --- TAB 3: HOME/ACTIVITY HISTORY ---
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📂 Uploaded PDFs")
            pdfs = st.session_state.user.get("pdf_history", [])
            if pdfs:
                for p in pdfs[::-1]:
                    st.success(f"📄 **{p['file']}**\n\n_{p['date']}_")
            else:
                st.info("No PDFs uploaded.")

        with col2:
            st.subheader("🗺️ Roadmaps Generated")
            maps = st.session_state.user.get("roadmap_history", [])
            if maps:
                for m in maps[::-1]:
                    st.info(f"📍 **{m['topic']}** ({m['level']})\n\n_{m['date']}_")
            else:
                st.info("No roadmaps created.")

# ================== 4. MAIN ROUTER ==================
if st.session_state.user is None:
    login_page()
else:
    # Ensure background is reset if user is already logged in
    reset_background_style()
    with st.sidebar:
        st.markdown(f"""
        <div class="sidebar-user">
            <h3>👤 {st.session_state.user['username']}</h3>
            <p>🏆 Score: {st.session_state.user.get('score', 0)}</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🏠 Home", use_container_width=True): 
            st.session_state.page = "home"
            st.rerun()
        if st.button("🗂️ Flashcards", use_container_width=True): 
            st.session_state.page = "flashcards"
            st.rerun()
        if st.button("✅ Quiz", use_container_width=True): 
            st.session_state.page = "quiz"
            st.rerun()
        if st.button("📈 Analytics", use_container_width=True): 
            st.session_state.page = "analytics"
            st.rerun()
        if st.button("📜 History", use_container_width=True): 
            st.session_state.page = "history"
            st.rerun()
        
        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.user = None
            st.rerun()
        
        # === FOOTER (COPYRIGHT) ===
        st.markdown("---")
        st.markdown(
            """
            <div style="text-align: center; color: #666; font-size: 12px; margin-top: 10px;">
                © 2026 AI Study Buddy<br>
                Built by <b>Anjali Kumari</b>
            </div>
            """, 
            unsafe_allow_html=True
        )

    page = st.session_state.get("page", "home")
    if page == "home": dashboard_page()
    elif page == "flashcards": flashcards_page()
    elif page == "quiz": quiz_page()
    elif page == "analytics": analytics_page()
    elif page == "history": history_page()