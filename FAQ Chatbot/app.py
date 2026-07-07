import streamlit as st
from chatbot import load_faqs, build_vectorizer, get_best_answer

st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖")

st.title("FAQ Chatbot")
st.caption("Ask me anything — I'll find the best answer from our knowledge base.")

# Load data once and cache it
@st.cache_resource
def setup():
    faqs = load_faqs('faqs.json')
    vectorizer, vectors = build_vectorizer(faqs)
    return faqs, vectorizer, vectors

faqs, vectorizer, vectors = setup()

# Suggested questions
st.markdown("**Suggested questions:**")
cols = st.columns(3)
suggestions = [
    "What are your working hours?",
    "How do I reset my password?",
    "What is your refund policy?",
]
for i, col in enumerate(cols):
    if col.button(suggestions[i], use_container_width=True):
        st.session_state['prefill'] = suggestions[i]

# Chat history
if 'messages' not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I'm your FAQ assistant. Ask me anything!"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "confidence" in msg:
            st.caption(f"Match confidence: {msg['confidence']}%")

# Input
prefill = st.session_state.pop('prefill', '')
user_input = st.chat_input("Type your question here...")

if prefill:
    user_input = prefill

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Get bot response
    answer, confidence = get_best_answer(user_input, faqs, vectorizer, vectors)

    if answer:
        response = answer
    else:
        response = "Sorry, I couldn't find a good match. Please try rephrasing, or contact support directly."
        confidence = 0

    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "confidence": confidence if confidence > 0 else None
    })

    with st.chat_message("assistant"):
        st.write(response)
        if confidence > 0:
            st.caption(f"Match confidence: {confidence}%")