from google.genai import types

from agent import run_agent

history = []
print("Pocket Agent is ready. Ask me anything (press Enter on an empty line to stop).")
while True:
    question = input("\nYou: ")
    if question == "":
        break
    history.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))
    print("\nAgent:", run_agent(history))
