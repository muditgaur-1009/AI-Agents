# app.py
import streamlit as st
from sales_agent import run_sales_agent

st.set_page_config(page_title="Sales Closer AI", page_icon="💼")

st.title("💼 AI Sales Closer")
st.write("Chat with our AI sales agent to qualify and close deals.")

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_input("Your message", placeholder="Start the sales call...")

if st.button("Send") and user_input:
    st.session_state.history.append(("user", user_input))
    st.write(f"**You:** {user_input}")
    st.write("**Agent:**")
    agent_reply = ""
    for chunk in run_sales_agent(user_input):
        agent_reply += chunk
        st.markdown(agent_reply)
    st.session_state.history.append(("agent", agent_reply))

if st.session_state.history:
    st.write("### Conversation History")
    for role, text in st.session_state.history:
        if role == "user":
            st.markdown(f"**You:** {text}")
        else:
            st.markdown(f"**Agent:** {text}")
