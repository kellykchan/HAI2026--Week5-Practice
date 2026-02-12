import os
import streamlit as st
import pandas as pd
from openai import OpenAI
from pydantic import BaseModel
from agent_panel import agent_panel

class FollowUpQuestions(BaseModel):
    questions: list[str]

def generate_followup_questions(original_question, answer, df_schema, client):
    """Generate logical follow-up questions based on analysis results."""
    prompt = f"""
    The user just asked: "{original_question}"
    
    The analysis provided this answer:
    {answer}
    
    Dataset schema:
    {df_schema}
    
    Based on these findings, suggest 2-3 logical follow-up questions that would help the user:
    - Dive deeper into interesting patterns
    - Explore related aspects of the data
    - Compare different segments or categories
    - Investigate potential causes or correlations
    
    Make questions specific and actionable. Frame them naturally as if continuing a conversation.
    """

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format=FollowUpQuestions,
        temperature=0.7
    )

    return response.choices[0].message.parsed.questions

def get_dataframe_schema(df):
    """Generate a schema description for the LLM."""
    schema = f"Columns: {df.columns.tolist()}\n"
    schema += f"Data types:\n{df.dtypes.to_string()}\n"
    schema += f"Shape: {df.shape}\n"
    schema += f"\nSample data (first 3 rows):\n{df.head(3).to_string()}"
    return schema

try:
    api_key = st.secrets["OPENAI_API_KEY"]
except Exception:
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.environ["OPENAI_API_KEY"]

client = OpenAI(api_key=api_key)

st.set_page_config(page_title="Data Analysis Tool", layout="wide")
st.title("New Interactive Data Analysis Tool")

# Initialize session state for follow-up questions
if 'current_question' not in st.session_state:
    st.session_state.current_question = ""
if 'trigger_analysis' not in st.session_state:
    st.session_state.trigger_analysis = False
if 'followup_questions' not in st.session_state:
    st.session_state.followup_questions = []
if 'last_analyzed_question' not in st.session_state:
    st.session_state.last_analyzed_question = ""

df = pd.read_csv('movies.csv')

with st.sidebar:
    st.header("Data Filters")

    all_columns = df.columns.tolist()
    selected_columns = st.multiselect(
        "Select columns to include:",
        all_columns,
        default=all_columns
    )

    if not selected_columns:
        st.error("Please select at least one column.")
        st.stop()

    filtered_df = df[selected_columns]

    st.subheader("Row Filters")

    if 'Genre' in filtered_df.columns:
        genres = filtered_df['Genre'].dropna().unique()
        selected_genres = st.multiselect(
            "Filter by Genre:",
            genres,
            default=genres.tolist()
        )
        filtered_df = filtered_df[filtered_df['Genre'].isin(selected_genres)]

    if 'Release Year' in filtered_df.columns:
        min_year = int(filtered_df['Release Year'].min())
        max_year = int(filtered_df['Release Year'].max())
        year_range = st.slider(
            "Filter by Release Year:",
            min_year,
            max_year,
            (min_year, max_year)
        )
        filtered_df = filtered_df[
            (filtered_df['Release Year'] >= year_range[0]) &
            (filtered_df['Release Year'] <= year_range[1])
        ]

    if 'IMDB Rating' in filtered_df.columns:
        min_rating = float(filtered_df['IMDB Rating'].min())
        max_rating = float(filtered_df['IMDB Rating'].max())
        rating_range = st.slider(
            "Filter by IMDB Rating:",
            min_rating,
            max_rating,
            (min_rating, max_rating)
        )
        filtered_df = filtered_df[
            (filtered_df['IMDB Rating'] >= rating_range[0]) &
            (filtered_df['IMDB Rating'] <= rating_range[1])
        ]

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Filtered Dataset")
    st.write(filtered_df)

    st.subheader("Ask a Question")
    user_question = st.text_input(
        "What would you like to know about this data?",
        placeholder="e.g., What is the average IMDB rating?",
        value=st.session_state.current_question,
        key="question_input"
    )
    show_chart = st.checkbox("Show chart")
    analyze_button = st.button("Analyze", type="primary")

with col2:
    # Determine the question to analyze
    should_analyze = False
    active_question = ""
    
    if st.session_state.trigger_analysis:
        # Follow-up question was clicked
        active_question = st.session_state.current_question
        should_analyze = True
        # Reset the trigger flag AFTER we've used it
        st.session_state.trigger_analysis = False
    elif analyze_button:
        # Manual analyze button was clicked
        active_question = user_question
        should_analyze = True
    
    # Track what we're analyzing
    if should_analyze and active_question:
        st.session_state.last_analyzed_question = active_question
        st.session_state.followup_questions = []  # Clear old follow-ups
    
    # Run the agent panel
    agent_panel(client, should_analyze, active_question, filtered_df, show_chart)
    
    # After rendering, check if we're done and should generate follow-ups
    from agent_panel import get_state
    
    phase = get_state("agent_phase")
    events = get_state("agent_events")
    
    # Generate follow-up questions when analysis is complete
    if phase == "done" and st.session_state.last_analyzed_question:
        
        # Check if we have a final answer
        if events and len(events) > 0:
            last_event = events[-1]
            
            if last_event.get("type") == "answer" and last_event.get("answer"):
                final_answer = last_event["answer"]
                
                # Only generate if we don't already have follow-ups for this question
                if not st.session_state.followup_questions:
                    with st.spinner("Generating follow-up questions..."):
                        schema = get_dataframe_schema(filtered_df)
                        followup_questions = generate_followup_questions(
                            st.session_state.last_analyzed_question,
                            final_answer,
                            schema,
                            client
                        )
                        st.session_state.followup_questions = followup_questions
                        st.rerun()  # Rerun to display the follow-ups
    
    # Display follow-up questions (persists across reruns)
    if st.session_state.followup_questions and phase == "done":
        st.write("---")
        st.write("**Continue exploring:**")
        
        for i, question in enumerate(st.session_state.followup_questions):
            if st.button(f"{question}", key=f"followup_{i}", use_container_width=True):
                st.session_state.current_question = question
                st.session_state.trigger_analysis = True
                st.session_state.followup_questions = []  # Clear old follow-ups
                st.rerun()