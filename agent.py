from dotenv import load_dotenv
from google import genai

load_dotenv()  # reads GEMINI_API_KEY from the .env file
client = genai.Client()
MODEL = "gemini-3.5-flash-lite"


# Chapter 3: a tool is an ordinary Python function. The docstring is what the model reads.
def calculate(expression: str) -> str:
    """Work out a maths expression such as 23 * 19 or (120 - 15) / 7. Use it for all arithmetic."""
    if not set(expression) <= set("0123456789+-*/(). ") or "**" in expression:
        return "Error: use only numbers, spaces and + - * / ( )"
    return str(eval(expression))
