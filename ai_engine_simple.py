"""
ai_engine_simple.py - Student-friendly version
"""

import json
import google.generativeai as genai

GEMINI_MODEL = "gemini-flash-latest"

SYSTEM_PROMPT = """You are a friendly academic advisor helping students understand their chances of graduation.
You extract information from casual, everyday language that a typical student would use.

EXTRACTION RULES:
1. Be lenient - students don't know academic jargon
2. Infer from context what you can
3. Use 999 for truly missing values (not 0!)

EXAMPLES of what students might say:
- "I'm 20 years old, male, getting As and Bs" → grade ~15-16
- "I'm struggling financially" → Debtor=1, Tuition=0
- "I have a scholarship" → Scholarship holder=1
- "I moved here for university" → Displaced=1
- "I'm a local student living with parents" → Displaced=0
- "My grades are decent, like 75% average" → grade=15 (75/5)
- "I failed a couple classes" → grade ~10-11
- "I'm a straight-A student" → grade ~17-18
- "I'm barely passing" → grade ~10

Respond with ONLY valid JSON in this exact format:
{
  "Age at enrollment": 20,
  "Gender": 1,
  "Scholarship holder": 0,
  "Displaced": 0,
  "Debtor": 0,
  "Tuition fees up to date": 1,
  "Curricular units 1st sem (grade)": 14.5,
  "Curricular units 2nd sem (grade)": 999
}

Use 999 for any field you genuinely cannot determine from the text.
"""

def extract_student_info(api_key: str, user_text: str) -> dict:
    """Extract student information from casual language."""
    genai.configure(api_key=api_key)
    
    prompt = f"""
    Analyze this student's description and extract the relevant information:
    
    "{user_text}"
    
    Return ONLY the JSON object with the fields above.
    Use 999 for any information not mentioned.
    Convert grades appropriately (percentage/5, letter grades to numbers).
    """
    
    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            system_instruction=SYSTEM_PROMPT
        )
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
            )
        )
        
        # Clean response
        raw_json = response.text.strip()
        if raw_json.startswith("```json"):
            raw_json = raw_json[7:]
        if raw_json.endswith("```"):
            raw_json = raw_json[:-3]
        
        return json.loads(raw_json)
        
    except Exception as e:
        print(f"Extraction error: {e}")
        # Return default with all 999s
        return {
            "Age at enrollment": 999,
            "Gender": 999,
            "Scholarship holder": 999,
            "Displaced": 999,
            "Debtor": 999,
            "Tuition fees up to date": 999,
            "Curricular units 1st sem (grade)": 999,
            "Curricular units 2nd sem (grade)": 999,
        }
