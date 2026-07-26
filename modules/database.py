import streamlit as st
import pymongo
import os
import certifi
from datetime import datetime
from passlib.context import CryptContext
from dotenv import load_dotenv

# Load Environment Variables
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")

# Password Hashing Config
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

@st.cache_resource
def init_mongo():
    """Initialize MongoDB Connection with caching and SSL context"""
    if not MONGO_URI:
        return None
    try:
        # certifi.where() fixes SSL certificate errors on some networks/clouds
        client = pymongo.MongoClient(MONGO_URI, tlsCAFile=certifi.where())
        db = client["ai_study_buddy_db"] # Make sure this matches your DB name
        return db["users"]
    except Exception as e:
        print(f"MongoDB Connection Error: {e}")
        return None

def register_user(email, password, username):
    """Register a new user with hashed password and default fields"""
    collection = init_mongo()
    if collection is None:
        return False, "Database connection failed. Check .env file."
        
    if collection.find_one({"email": email}):
        return False, "Email already registered"
    
    # Create new user document with all necessary fields
    user_data = {
        "email": email,
        "username": username,
        "password": pwd_context.hash(password), # Securely hash the password
        "score": 0,
        "pdfs_uploaded": 0,
        "flashcards": [],
        "quiz_history": [],
        "pdf_history": [],      # For Home Activity Tracking
        "roadmap_history": [],  # For Roadmap Tracking
        "joined_at": datetime.now()
    }
    
    try:
        collection.insert_one(user_data)
        return True, "Account created successfully!"
    except Exception as e:
        return False, f"Error creating account: {e}"

def authenticate_user(email, password):
    """Authenticate user by checking hashed password"""
    collection = init_mongo()
    if collection is None: 
        return None
    
    user = collection.find_one({"email": email})
    
    # Verify password hash
    if user and pwd_context.verify(password, user["password"]):
        # Convert ObjectId to string for Streamlit session compatibility
        user["_id"] = str(user["_id"])
        return user
    return None

def update_user_stat(email, key, value, operation="add"):
    """
    Updates user stats in MongoDB and keeps local Session State in sync.
    operation='add': Increment a number (e.g., score + 10)
    operation='append': Add item to a list (e.g., new flashcard, history log)
    """
    collection = init_mongo()
    if collection is None: return

    if operation == "add":
        # Database Update
        collection.update_one({"email": email}, {"$inc": {key: value}})
        
        # Local Session Update
        if "user" in st.session_state and st.session_state.user:
            # Ensure the key exists locally
            if key not in st.session_state.user:
                st.session_state.user[key] = 0
            st.session_state.user[key] += value

    elif operation == "append":
        # Database Update
        collection.update_one({"email": email}, {"$push": {key: value}})
        
        # Local Session Update 
        if "user" in st.session_state and st.session_state.user:
            # Ensure the list exists locally
            if key not in st.session_state.user:
                st.session_state.user[key] = []
            st.session_state.user[key].append(value)

def delete_flashcard(email, index):
    """
    Deletes a flashcard by index and syncs local state.
    """
    collection = init_mongo()
    if collection is None: return
    
    user = collection.find_one({"email": email})
    
    if user and "flashcards" in user:
        cards = user["flashcards"]
        
        if 0 <= index < len(cards):
            del cards[index]
            
            # Update DB with the new list
            collection.update_one({"email": email}, {"$set": {"flashcards": cards}})
            
            # Update Local Session
            if "user" in st.session_state and st.session_state.user:
                st.session_state.user["flashcards"] = cards