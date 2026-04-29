import streamlit as st
import pandas as pd
import numpy as np
import joblib
import google.generativeai as genai
from ai_engine_simple import extract_student_info

# Page config
st.set_page_config(
    page_title="Student Success Predictor",
    page_icon="🎓",
    layout="centered"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-card {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        text-align: center;
    }
    .warning-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        text-align: center;
        color: white;
    }
    .info-card {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.75rem 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>🎓 Student Success Predictor</h1>
    <p>Tell me about yourself - I'll predict your academic future!</p>
</div>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    try:
        model = joblib.load('student_model_simple.pkl')
        scaler = joblib.load('scaler.pkl')
        features = joblib.load('features_simple.pkl')
        return model, scaler, features
    except FileNotFoundError:
        st.error("⚠️ Model files not found. Please run train_simple_model.py first!")
        st.stop()

model, scaler, features = load_models()

# Example prompts for inspiration
examples = st.expander("💡 Need inspiration? Click for examples")
with examples:
    st.markdown("""
    **Try saying something like:**
    - *"I'm 20 years old, male, getting good grades (around 80%), I have a scholarship, and I pay my tuition on time."*
    - *"I'm struggling financially, my grades are barely passing, and I'm worried about dropping out."*
    - *"I'm a 19-year-old female student, local resident, doing well in classes (mostly As and Bs), no debts."*
    - *"I moved here from another city for university. I have a part-time job and my grades are average."*
    """)

# User input
user_input = st.text_area(
    "📝 Tell me about yourself:",
    placeholder="""
    Example: I'm 21 years old, male. My grades are pretty good - around 85% average. 
    I have a scholarship and my tuition is paid up. No debts, living locally.
    """,
    height=150
)

# API Key input - simple text box instead of secrets
st.caption("🔑 Google Gemini API Key (required for AI analysis)")
api_key = st.text_input(
    "Enter your Gemini API Key:",
    type="password",
    placeholder="AIzaSy...",
    help="Get your free API key from https://makersuite.google.com/app/apikey"
)

# Confidence threshold slider
st.caption("⚙️ Prediction sensitivity (higher = more confident predictions)")
confidence_threshold = st.slider("", 0.5, 0.9, 0.65, 0.05, 
                                   label_visibility="collapsed")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    analyze_button = st.button("🔮 Predict My Future", use_container_width=True)

if analyze_button and user_input:
    if not api_key:
        st.error("🔑 Please enter your Gemini API Key first! Get one for free at https://makersuite.google.com/app/apikey")
        st.stop()
    
    with st.spinner("🧠 Analyzing your profile..."):
        # Extract info
        extracted = extract_student_info(api_key, user_input)
        
        # Show what was extracted
        st.subheader("📋 What I understood from your description:")
        
        # Create two columns for better display
        col_left, col_right = st.columns(2)
        
        display_data = {}
        missing_fields = []
        
        for i, feature in enumerate(features):
            value = extracted.get(feature, 999)
            
            # Format for display
            if value == 999:
                display_value = "❓ Not mentioned"
                missing_fields.append(feature)
            else:
                if "grade" in feature.lower():
                    display_value = f"{value:.1f}/20"
                elif "Age" in feature:
                    display_value = f"{int(value)} years old"
                elif feature == "Gender":
                    display_value = "Male" if value == 1 else "Female" if value == 0 else "❓"
                elif feature in ["Scholarship holder", "Displaced", "Debtor", "Tuition fees up to date"]:
                    display_value = "✅ Yes" if value == 1 else "❌ No" if value == 0 else "❓"
                else:
                    display_value = str(value)
            
            # Distribute to columns
            if i < len(features) // 2:
                col_left.metric(feature.replace("Curricular units ", "").replace(" (grade)", ""), 
                                display_value)
            else:
                col_right.metric(feature.replace("Curricular units ", "").replace(" (grade)", ""), 
                                display_value)
        
        # Check if we have enough info
        missing_count = len(missing_fields)
        total_fields = len(features)
        
        if missing_count > total_fields // 2:
            st.warning(f"⚠️ I'm missing {missing_count} pieces of information. Can you tell me about:")
            for field in missing_fields[:5]:
                nice_name = field.replace("Curricular units 1st sem (grade)", "your grades")
                nice_name = nice_name.replace("Curricular units 2nd sem (grade)", "your second semester grades")
                nice_name = nice_name.replace("Scholarship holder", "scholarship status")
                nice_name = nice_name.replace("Debtor", "if you have debts")
                nice_name = nice_name.replace("Tuition fees up to date", "tuition payment status")
                st.write(f"  • {nice_name}")
            st.info("💡 Add more details and try again for a better prediction!")
        
        # Prepare features for prediction
        feature_values = []
        for feature in features:
            val = extracted.get(feature, 999)
            if val == 999:
                # Use educated defaults based on averages
                if "grade" in feature:
                    val = 12.0  # Average grade
                elif "Age" in feature:
                    val = 22  # Typical student age
                elif feature == "Gender":
                    val = 0  # Default to female
                else:
                    val = 0  # Default to No for binary fields
            feature_values.append(val)
        
        # Make prediction
        X_input = pd.DataFrame([feature_values], columns=features)
        X_scaled = scaler.transform(X_input)
        
        prediction = model.predict(X_scaled)[0]
        probabilities = model.predict_proba(X_scaled)[0]
        
        max_prob = max(probabilities)
        
        st.divider()
        
        # Show prediction with confidence
        if max_prob < confidence_threshold:
            st.warning("🎲 I'm not very confident with this prediction. Please provide more details about yourself!")
            st.info(f"Current confidence: {max_prob:.0%} (need >{confidence_threshold:.0%})")
            st.markdown("**What would help:**")
            st.markdown("- Your approximate grades (e.g., 'I get around 75%')")
            st.markdown("- Scholarship status")
            st.markdown("- Whether you have any debts")
            st.markdown("- If you moved for university")
        
        # Results based on prediction
        if prediction == 0:  # Dropout
            st.markdown("""
            <div class="warning-card">
                <h2>⚠️ High Risk of Dropping Out</h2>
                <p>The patterns in your profile suggest you might be at risk.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.subheader("💪 How to improve your chances:")
            st.markdown("""
            - **Seek academic support** - Tutoring, study groups, or office hours
            - **Talk to a financial aid counselor** about your situation
            - **Connect with student services** - Many universities offer free counseling
            - **Consider reducing course load** - It's okay to take fewer classes
            - **Join study groups** - You're not alone in this
            """)
            
        elif prediction == 1:  # Enrolled but might struggle
            st.markdown("""
            <div class="info-card">
                <h2>📚 On Track - Keep Going!</h2>
                <p>Your profile shows you're currently enrolled and doing okay, but there's room for improvement.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.progress(probabilities[1], text="Current progress trajectory")
            
            st.subheader("🚀 Tips to go from 'OK' to 'Great':")
            st.markdown("""
            - **Aim for consistent study habits** - Small daily efforts add up
            - **Get involved on campus** - Connected students graduate at higher rates
            - **Plan your course schedule carefully** - Balance hard and easy classes
            - **Use professor office hours** - They want you to succeed
            """)
            
        else:  # Graduate
            st.markdown("""
            <div class="success-card">
                <h2>🎉 High Chance of Graduation!</h2>
                <p>Your profile looks strong! Keep up the great work! 🌟</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.balloons()
            
            st.subheader("💡 How to maintain this trajectory:")
            st.markdown("""
            - **Keep doing what you're doing** - It's clearly working!
            - **Consider internships** - Real-world experience is valuable
            - **Build your network** - Connect with professors and peers
            - **Plan for post-graduation** - Start thinking about career goals now
            """)
        
        # Show confidence meter
        st.caption(f"Prediction confidence: {max_prob:.0%}")
        
        # Add disclaimer
        st.caption("""
        ⚠️ **Disclaimer**: This is an AI prediction based on historical data patterns. 
        Your actual outcome depends on many factors. Use this as guidance, not absolute truth.
        """)

elif analyze_button and not user_input:
    st.warning("Please tell me about yourself first! Try the example above for inspiration.")
