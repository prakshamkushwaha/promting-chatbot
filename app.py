import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

st.title("Prompts Prediction")

role = st.selectbox(
    "Select your role",
    ["AI Engineer", "Data Scientist", "Data Analyst"],
)
goal = st.text_input("What is your goal?")
context = st.text_area("Tell me about your experience")

template = PromptTemplate(
    template="You are a senior {role} working in a company with the goal: {goal}. Context: {context}",
    input_variables=["role", "goal", "context"],
)

if st.button("Answer"):
    if not goal or not context:
        st.warning("Please enter both your goal and experience.")
    else:
        prompt = template.invoke({"role": role, "goal": goal, "context": context})
        model = ChatOpenAI(
            model="llama3.2",
            base_url="http://localhost:11434/v1",
            api_key="ollama",
        )
        with st.spinner("Generating response..."):
            try:
                response = model.invoke(prompt)
                st.write(response.content)
            except Exception as e:
                st.error(
                    f"Could not connect to Ollama. Make sure Ollama is running and you ran 'ollama pull llama3.2'.\n\nDetails: {e}"
                )