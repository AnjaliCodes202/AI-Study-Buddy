# 🎓 AI Study Buddy (RAG-Based Learning Assistant)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge\&logo=python\&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge\&logo=streamlit\&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Enabled-green?style=for-the-badge)
![MongoDB](https://img.shields.io/badge/Database-MongoDB-green?style=for-the-badge\&logo=mongodb\&logoColor=white)

---

## 📌 Overview

**AI Study Buddy** is an intelligent academic assistant that transforms static study material into an **interactive AI-powered learning system**.

It uses **Retrieval-Augmented Generation (RAG)** to allow students to:

* Chat with PDFs
* Generate quizzes & flashcards
* Visualize learning roadmaps
* Track learning progress

Unlike generic chatbots, responses are **grounded in uploaded documents**, ensuring higher accuracy and relevance.

---

## 🚀 Key Features

### 🤖 RAG-Based AI Tutor

* Ask questions directly from uploaded PDFs
* Uses **FAISS vector search + embeddings**
* Ensures context-aware, document-grounded answers

---

### 🗺️ Learning Roadmap Generator

* Generates **Graphviz-based visual learning paths**
* Adjustable difficulty: Easy / Medium / Hard

---

### 📝 Quiz Generator

* Auto-generates:

  * MCQs
  * Theory questions
* Supports both:

  * General topics
  * PDF-based content

---

### 🗂️ Flashcards

* Converts notes into **quick revision cards**
* Supports manual + AI-generated flashcards

---

### 📊 Learning Analytics

* Tracks:

  * Quiz scores
  * Study activity
  * Flashcard usage
* Visualized using **Altair charts**

---

### 🔐 Authentication System

* Secure login/signup
* Password hashing using **bcrypt**
* User data stored in **MongoDB**

---

## 🏗️ Project Architecture

The application follows a **modular structure**:

```
app.py                → UI Layer (Streamlit)
modules/
   database/          → MongoDB operations
   rag_engine.py      → PDF processing + retrieval + AI
   algorithms.py      → quiz, flashcards, roadmap logic
```

This improves:

* maintainability
* scalability
* separation of concerns

---

## 🛠️ Tech Stack

| Layer         | Technology     |
| ------------- | -------------- |
| Frontend      | Streamlit      |
| Backend       | Python         |
| LLM           | Groq (Llama 3) |
| Vector DB     | FAISS          |
| Database      | MongoDB        |
| Embeddings    | FastEmbed      |
| Visualization | Altair         |

---

## 📦 Installation & Setup

### 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Study-Buddy.git
cd AI-Study-Buddy
```

---

### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Configure Environment Variables

Create `.env` file:

```env
GROQ_API_KEY=your_api_key
MONGO_URI=your_mongodb_uri
```

---

### 5. Run Application

```bash
streamlit run app.py
```

---

## 📌 Use Cases

* 📚 Students revising lecture PDFs
* 🧠 Quick concept understanding
* 📝 Automated test preparation
* 🔁 Active recall using flashcards

---

## 🔮 Future Improvements

* Voice-based AI interaction
* Real-time collaborative study mode
* Mobile-friendly UI
* Offline inference support

---

## 👩‍💻 Author

**Anjali Singh**

