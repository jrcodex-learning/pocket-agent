from google.genai import types

from agent import MODEL, calculate, client

config = types.GenerateContentConfig(
    tools=[calculate],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)
question = "What is 48271 * 9183?"
history = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]

# 1. Ask. The model doesn't answer: it asks for a tool.
response = client.models.generate_content(model=MODEL, contents=history, config=config)
function_call = response.function_calls[0]
print("The model wants:", function_call.name, dict(function_call.args))

# 2. Run the tool ourselves.
result = calculate(**function_call.args)
print("Our Python says:", result)

# 3. Send the result back, with everything said so far. Now it can answer.
history.append(response.candidates[0].content)
history.append(types.Content(role="user", parts=[
    types.Part.from_function_response(name=function_call.name, response={"result": result})
]))
response = client.models.generate_content(model=MODEL, contents=history, config=config)
print("The model answers:", response.text)
