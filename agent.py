from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # reads GEMINI_API_KEY from the .env file
client = genai.Client()
MODEL = "gemini-3.5-flash-lite"


# Chapter 3: a tool is an ordinary Python function. The docstring is what the model reads.
def calculate(expression: str) -> str:
    """Work out a maths expression such as 23 * 19 or (120 - 15) / 7. Use it for all arithmetic."""
    if not set(expression) <= set("0123456789+-*/(). ") or "**" in expression:
        return "Error: use only numbers, spaces and + - * / ( )"
    return str(eval(expression))


TOOLS = [calculate]
TOOLS_BY_NAME = {tool.__name__: tool for tool in TOOLS}


# Chapter 4: the agent loop
def run_tool(name, args):
    tool = TOOLS_BY_NAME[name]
    return str(tool(**args))


def run_agent(history, show_step=print, max_steps=8):
    config = types.GenerateContentConfig(
        tools=TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # we run the loop
    )
    for step in range(max_steps):
        response = client.models.generate_content(model=MODEL, contents=history, config=config)
        history.append(response.candidates[0].content)  # keep what the model said or asked for
        if not response.function_calls:
            return response.text  # no tool wanted: this is the answer
        results = []
        for function_call in response.function_calls:
            show_step(f"Using {function_call.name} {dict(function_call.args)}")
            result = run_tool(function_call.name, dict(function_call.args))
            show_step(f"Result: {result[:200]}")
            results.append(types.Part.from_function_response(name=function_call.name, response={"result": result}))
        history.append(types.Content(role="user", parts=results))
    return f"I stopped after {max_steps} steps without an answer. Try a simpler question."
