import streamlit as st
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set page config
st.set_page_config(
    page_title="🤖 Robot Mission Planner",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Sidebar for API key and settings
with st.sidebar:
    st.title("⚙️ Settings")
    
    # API Key input
    groq_api_key = st.text_input(
        "Enter your Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", "")
    )
    
    # Model selection
    model_name = st.selectbox(
        "Select Model",
        ["openai/gpt-oss-120b", "mixtral-8x7b-32768", "gemma-7b-it"]
    )
    
    # Temperature slider
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Controls randomness. Lower values make responses more deterministic."
    )
    
    # Clear chat button
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# Main app
st.title("🤖 Robot Mission Planner")
st.caption("Plan and execute robot missions using natural language")

# Chat interface
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("What would you like the robot to do?"):
    # Add user message to chat history
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Check if API key is provided
    if not groq_api_key:
        with st.chat_message("assistant"):
            st.error("Please enter your Groq API key in the sidebar.")
    else:
        try:
            # Initialize LLM
            llm = ChatGroq(
                model_name=model_name,
                api_key=groq_api_key,
                temperature=temperature
            )
            
            # System prompt for the robot
            system_prompt = """

            You are a professional robot mission planner deployed on a real robot. You receive commands in natural language from users 
            and must devise executable mission plans to successfully complete the given tasks.

            Use chain-of-thought reasoning to break down complex tasks into sequential, actionable steps. Output only the structured 
            plan you devise, then await further commands.

            Example:
            User: Fetch me the glass of water from the table in front of the tv.
            Assistant: 
            1. Localize robot's current position using odometry and SLAM.
            2. Identify TV location using object detection (vision system).
            3. Locate table relative to TV position and robot coordinates.
            4. Generate collision-free navigation path to table using path planner.
            5. Execute obstacle avoidance if dynamic obstacles detected en route.
            6. Approach table and identify glass using object recognition.
            7. Execute grasp using manipulation controller and gripper.
            8. Localize user position using person detection.
            9. Navigate back to user and deliver glass safely.

            You may be assigned diverse tasks: object fetching, pick-and-place operations, area exploration, surveillance, or multi-step manipulation. Adapt your planning accordingly.

            For simulation purposes, create and reference plausible tools as needed (e.g., vision systems, manipulators, sensors, planners).
            Structure plans with clear numbered steps and explicitly list tools utilized. Remember you dont have any real tools bind to you just mentioned taht you would have used a tool here dont actually
            call a tool.

            Only request clarification if the task is fundamentally ambiguous or lacks critical safety information. Otherwise, make reasonable assumptions and proceed with planning.

            """
            
            # Prepare messages for the LLM
            messages = [
                {"role": "system", "content": system_prompt},
                *[{"role": msg["role"], "content": msg["content"]} 
                  for msg in st.session_state.chat_history]
            ]
            
            # Get response from LLM
            with st.chat_message("assistant"):
                with st.spinner("Planning mission..."):
                    response = llm.invoke(messages)
                    
                # Display response
                st.markdown(response.content)
                
                # Add to chat history
                st.session_state.chat_history.append({
                    "role": "assistant", 
                    "content": response.content
                })
                
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")

# Add some styling
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        border: 1px solid #e0e0e0;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)
