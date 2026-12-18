from dotenv import load_dotenv
from google import genai

load_dotenv()  # reads GEMINI_API_KEY from the .env file
client = genai.Client()
MODEL = "gemini-3.5-flash-lite"
