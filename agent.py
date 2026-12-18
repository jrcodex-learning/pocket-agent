from pathlib import Path

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()  # reads GEMINI_API_KEY from the .env file
client = genai.Client()
MODEL = "gemini-3.5-flash-lite"
HEADERS = {"User-Agent": "pocket-agent (a learning project)"}
WORKSPACE = Path("workspace")


# Chapter 3: a tool is an ordinary Python function. The docstring is what the model reads.
def calculate(expression: str) -> str:
    """Work out a maths expression such as 23 * 19 or (120 - 15) / 7. Use it for all arithmetic."""
    if not set(expression) <= set("0123456789+-*/(). ") or "**" in expression:
        return "Error: use only numbers, spaces and + - * / ( )"
    return str(eval(expression))


# Chapter 5: tools that reach the internet
def get_weather(city: str) -> str:
    """Get the current weather and the forecast for the next 3 days in a city."""
    response = requests.get(f"https://wttr.in/{city}", params={"format": "j1"}, headers=HEADERS, timeout=10)
    if response.status_code != 200:
        return f"Error: no weather found for {city}"
    data = response.json()
    now = data["current_condition"][0]
    report = f"Now in {city}: {now['temp_C']}°C, {now['weatherDesc'][0]['value']}."
    for day in data["weather"]:
        report += f" {day['date']}: {day['mintempC']} to {day['maxtempC']}°C."
    return report


def search_wikipedia(query: str) -> str:
    """Look something up on Wikipedia and return the opening paragraphs of the best match."""
    data = requests.get("https://en.wikipedia.org/w/api.php", params={
        "action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrlimit": 1,
        "prop": "extracts", "exintro": 1, "explaintext": 1,
    }, headers=HEADERS, timeout=10).json()
    if "query" not in data:
        return f"Error: nothing on Wikipedia for {query}"
    page = list(data["query"]["pages"].values())[0]
    return page["title"] + ": " + page["extract"][:1500]  # the opening paragraphs, at most 1500 letters


# Chapter 6: tools that touch your files, only inside the workspace folder
def list_notes() -> str:
    """List the note files in the workspace folder."""
    names = [file.name for file in WORKSPACE.glob("*.txt")]
    if not names:
        return "No notes yet."
    return ", ".join(names)


def read_note(name: str) -> str:
    """Read one note file from the workspace folder, for example ideas.txt."""
    path = WORKSPACE / Path(name).name  # .name drops any folders, so it can't leave the workspace
    if not path.exists():
        return f"Error: there is no note called {path.name}"
    return path.read_text(encoding="utf-8")


def save_note(name: str, text: str) -> str:
    """Save text as a new .txt note in the workspace folder. It never replaces an existing note."""
    path = WORKSPACE / Path(name).name
    if path.suffix != ".txt":
        return "Error: note names must end in .txt"
    if path.exists():
        return f"Error: {path.name} already exists. Choose another name."
    path.write_text(text, encoding="utf-8")
    return f"Saved {path.name}"


TOOLS = [calculate, get_weather, search_wikipedia, list_notes, read_note, save_note]
TOOLS_BY_NAME = {tool.__name__: tool for tool in TOOLS}

# Chapter 7: instructions the model reads before every conversation
INSTRUCTIONS = """You are a helpful study assistant.
Use your tools whenever they help: never do arithmetic in your head, and look facts up instead of guessing.
If a tool returns an error, fix your request or explain the problem. Never work around a tool's rules.
Keep answers short and say which tools you used."""


# Chapter 4: the agent loop
def run_tool(name, args):
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        return f"Error: there is no tool called {name}"
    try:
        return str(tool(**args))
    except Exception as error:  # chapter 5: the internet can fail, so tell the model instead of crashing
        return f"Error: {error}"


def run_agent(history, show_step=print, max_steps=8):
    config = types.GenerateContentConfig(
        system_instruction=INSTRUCTIONS,
        tools=TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # we run the loop
    )
    for step in range(max_steps):
        try:
            response = client.models.generate_content(model=MODEL, contents=history, config=config)
        except errors.APIError as error:  # chapter 8: busy (503), too many requests (429), bad key (400)
            return f"The AI service said: {error.code} {error.status}. Wait a minute, then ask again."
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
