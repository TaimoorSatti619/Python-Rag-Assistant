import os

from dotenv import load_dotenv
from google import genai


# Step 1: Load environment variables
load_dotenv()


# Step 2: Get Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# Step 3: Initialize Gemini client
client = genai.Client(api_key=api_key)


# Step 4: Send a prompt to Gemini
response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Explain Python programming language in simple words."
)


# Step 5: Display Gemini response
print("\nGemini Response:\n")
print(response.text)


# Step 6: Close client
client.close()