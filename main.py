from google.genai import types

from agent import run_agent

question = "What is 1234 * 5678, and then divide that by 3?"
history = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
print("Agent:", run_agent(history))
