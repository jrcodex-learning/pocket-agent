from google.genai import types

from agent import run_agent

question = "What will the weather be like in Pune this week? And when was Shaniwar Wada built?"
history = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
print("Agent:", run_agent(history))
