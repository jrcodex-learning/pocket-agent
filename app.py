import streamlit as st
from google.genai import types

from agent import run_agent

st.title("Pocket Agent")
st.caption("A study assistant that uses tools: a calculator, the weather, Wikipedia and your notes.")

if "history" not in st.session_state:
    st.session_state.history = []  # what the model sees, tool steps included
    st.session_state.chat = []  # what we show: (who, text) pairs

for who, text in st.session_state.chat:
    st.chat_message(who).write(text)

question = st.chat_input("Ask me anything")
if question:
    st.chat_message("user").write(question)
    st.session_state.chat.append(("user", question))
    st.session_state.history.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))
    with st.chat_message("assistant"):
        with st.status("Working on it…") as status:
            answer = run_agent(st.session_state.history, show_step=st.write)
            status.update(label="Show the steps", state="complete")
        st.write(answer)
    st.session_state.chat.append(("assistant", answer))
