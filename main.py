from google.genai import types

from agent import run_agent

question = "Look up Ada Lovelace on Wikipedia, then save two sentences about her as a note called ada.txt."
history = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
print("Agent:", run_agent(history))
