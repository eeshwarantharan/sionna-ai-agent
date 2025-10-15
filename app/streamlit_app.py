import streamlit as st
from pathlib import Path
import os
import time
import json
import re
import argparse

# Import the main agent creation function and config from your backend
from main import get_agent
from config import DEFAULT_CHAT_MEMORY_PATH

# --- Page Configuration ---
st.set_page_config(
    page_title='Sionna AI Agent',
    layout='wide',
    initial_sidebar_state='expanded'
)

# --- Custom CSS for Aesthetics ---
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='40' height='40' viewBox='0 0 40 40'%3E%3Cg fill-rule='evenodd'%3E%3Cg fill='%232E3A47' fill-opacity='0.4'%3E%3Cpath d='M0 38.59l2.83-2.83 1.41 1.41L1.41 40H0v-1.41zM0 1.4l2.83 2.83 1.41-1.41L1.41 0H0v1.41zM38.59 40l-2.83-2.83 1.41-1.41L40 38.59V40h-1.41zM40 1.41l-2.83 2.83-1.41-1.41L38.59 0H40v1.41z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E");
        background-color: #0F172A; /* Fallback color */
    }

    /* Sidebar styling */
    .css-1d391kg {
        background-color: rgba(15, 23, 42, 0.8);
        backdrop-filter: blur(5px);
        border-right: 1px solid #334155;
    }

    /* Chat bubble styling */
    .stChatMessage {
        background-color: #1E293B;
        border-radius: 10px;
        border: 1px solid #334155;
        padding: 1rem;
    }

    /* Make buttons more appealing */
    .stButton > button {
        border-radius: 8px;
        border: 1px solid #38BDF8;
        background-color: transparent;
        color: #E2E8F0;
        transition: all 0.2s ease-in-out;
    }
    .stButton > button:hover {
        border-color: #7DD3FC;
        background-color: rgba(56, 189, 248, 0.1);
        color: #FFFFFF;
    }
    .stButton > button:focus {
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# --- Helper Functions ---
def save_chat_history(chat_id, messages):
    """Saves a chat session to a JSON file."""
    Path(st.session_state.memory_path).mkdir(exist_ok=True)
    file_path = st.session_state.memory_path / f"{chat_id}.json"
    with open(file_path, 'w') as f:
        json.dump(messages, f, indent=2)

def load_all_chats():
    """Loads all chat histories and assigns sequential names."""
    chats = {}
    display_names = {}
    if st.session_state.memory_path.exists():
        chat_files = sorted(st.session_state.memory_path.glob("chat_*.json"), key=os.path.getmtime, reverse=True)
        for i, file_path in enumerate(chat_files):
            chat_id = file_path.stem
            display_names[chat_id] = f"Chat {len(chat_files) - i}"
            with open(file_path, 'r') as f:
                try:
                    chats[chat_id] = json.load(f)
                except json.JSONDecodeError:
                    st.warning(f"Could not load chat: {file_path}. File may be corrupt.")
    return chats, display_names

def extract_code(text: str) -> str:
    """Extracts Python code from a Markdown ```python block."""
    match = re.search(r'```python\n(.*?)```', text, re.DOTALL)
    return match.group(1).strip() if match else ""


# --- App Initialization ---
parser = argparse.ArgumentParser()
parser.add_argument('--chat', type=str, help='Filename of the chat to load on startup (e.g., chat_1234567890).')
provider_group = parser.add_mutually_exclusive_group()
provider_group.add_argument('--hf', action='store_const', dest='llm_provider', const='hf', help="Use Hugging Face model (default).")
provider_group.add_argument('--gemini', action='store_const', dest='llm_provider', const='gemini', help="Use Google Gemini model.")
parser.set_defaults(llm_provider='hf')

try:
    args, _ = parser.parse_known_args() # Use parse_known_args in Streamlit
except SystemExit:
    args = parser.parse_args([])

# Initialize session state variables
if 'llm_provider' not in st.session_state:
    st.session_state.llm_provider = args.llm_provider

if 'agent' not in st.session_state:
    with st.spinner(f"Initializing AI Agent with {st.session_state.llm_provider.upper()}..."):
        try:
            st.session_state.agent = get_agent(llm_provider=st.session_state.llm_provider)
        except Exception as e:
            st.session_state.agent = None
            st.error(f"**Fatal Error:** Could not initialize the AI agent. Please ensure the required API key is set in your environment.  \n**Details:** {e}", icon="🚨")
            st.stop()

if 'memory_path' not in st.session_state:
    st.session_state.memory_path = DEFAULT_CHAT_MEMORY_PATH

if 'chats' not in st.session_state:
    st.session_state.chats, st.session_state.chat_display_names = load_all_chats()

if 'active_chat_id' not in st.session_state:
    st.session_state.active_chat_id = args.chat or next(iter(st.session_state.chats), None)


# --- Sidebar UI ---
with st.sidebar:
    st.title("🤖 Sionna AI Agent")
    st.info(f"**Model:** `{st.session_state.agent['llm_provider'].upper()}`")
    
    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        new_chat_id = f"chat_{int(time.time())}"
        st.session_state.active_chat_id = new_chat_id
        st.session_state.chats[new_chat_id] = []
        # Update display names
        _, st.session_state.chat_display_names = load_all_chats()
        st.rerun()

    st.markdown("---")
    st.markdown("### Chat History")

    if not st.session_state.chats:
        st.caption("No past chats found.")
    else:
        chat_container = st.container(height=400)
        with chat_container:
            for chat_id, display_name in st.session_state.chat_display_names.items():
                if st.button(display_name, key=chat_id, use_container_width=True, type="secondary" if st.session_state.active_chat_id != chat_id else "primary"):
                    st.session_state.active_chat_id = chat_id
                    st.rerun()

    with st.expander("⚠️ Advanced Settings"):
        st.warning("Rebuilding the knowledge base can take several minutes.")
        if st.button('Rebuild Knowledge Base', use_container_width=True):
            with st.spinner('Rebuilding knowledge base... Please wait.'):
                st.session_state.agent = get_agent(rebuild=True, nbconvert=True, llm_provider=st.session_state.llm_provider)
            st.success("Knowledge base rebuilt successfully!")
            st.rerun()

# --- Main Chat UI ---
if st.session_state.active_chat_id:
    messages = st.session_state.chats[st.session_state.active_chat_id]
    
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)

    if prompt := st.chat_input("Ask about Sionna, e.g., 'Show me how to create a MIMO channel...'"):
        if not st.session_state.agent:
            st.error("Agent is not available. Please restart.")
        else:
            messages.append({"role": "user", "content": prompt})
            st.chat_message("user").markdown(prompt)

            with st.chat_message("assistant"):
                status = st.status("Thinking...", expanded=True)
                
                # Fetch the agent's functions from session state
                answer_question_func = st.session_state.agent['answer_question']
                edit_code_func = st.session_state.agent['edit_code']
                
                status.update(label="1/3 - Routing query and retrieving documents...", state="running")
                draft_answer = answer_question_func(prompt)
                
                status.update(label="2/3 - Reviewing and correcting generated code...", state="running")
                draft_code = extract_code(draft_answer)
                
                if draft_code:
                    corrected_code_response = edit_code_func(question=prompt, draft_code=draft_code)
                    corrected_code = extract_code(corrected_code_response)
                    # Replace code block robustly
                    if corrected_code:
                        final_answer = draft_answer.replace(f"```python\n{draft_code}\n```", f"```python\n{corrected_code}\n```")
                    else: # If editor fails, return the original draft with a note
                        final_answer = draft_answer + "\n\n> *Note: The code editor failed to refine this snippet.*"
                else:
                    final_answer = draft_answer

                status.update(label="Answer generated!", state="complete", expanded=False)
                
                st.markdown(final_answer, unsafe_allow_html=True)
                messages.append({"role": "assistant", "content": final_answer})
                save_chat_history(st.session_state.active_chat_id, messages)
else:
    # Welcome screen
    st.info("👋 Welcome to the Sionna AI Agent! Click '➕ New Chat' in the sidebar to get started.")


