
import streamlit as st
import tempfile
import os

from rag import (
    create_vectorstore,
    generate_answer,
    convert_for_speech
)

from voice import (
    speech_to_text,
    text_to_speech,
    VOICES
)

st.set_page_config(
    page_title="Thanglish Voice RAG",
    page_icon="🎙️",
    layout="centered"
)

st.title("🎙️ Thanglish Voice Assistant")
st.caption("Ungaloda AI assistant!")

# Session state
if "history" not in st.session_state:
    st.session_state.history = []

if "ready" not in st.session_state:
    st.session_state.ready = False

# Voice selection
selected_voice = st.selectbox(
    "Choose your assistant voice",
    list(VOICES.keys())
)

voice_id = VOICES[selected_voice]

st.divider()

# Upload PDF
st.subheader("📄 Upload Knowledge Documents")

uploaded_pdf = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_pdf:
    if st.button("Process PDF"):
        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False
        ) as temp:
            temp.write(uploaded_pdf.getvalue())
            pdf_path = temp.name

        with st.spinner("Document process aagudhu..."):
            count = create_vectorstore(pdf_path)

        os.remove(pdf_path)

        st.session_state.ready = True
        st.success(
            f"PDF processed successfully! {count} chunks created."
        )

st.divider()

# Chat history
for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Text input
question = st.chat_input(
    "Unga question type pannunga..."
)

# Voice input
st.subheader("🎤 Ask using your voice")

audio_input = st.audio_input(
    "Record your Thanglish question"
)

if audio_input is not None:
    if st.button("Process Voice"):
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp:
            temp.write(audio_input.getvalue())
            audio_path = temp.name

        with st.spinner("Unga voice understand pannudhu..."):
            question = speech_to_text(audio_path)

        os.remove(audio_path)

        st.info(f"Recognized: {question}")

if question:
    st.session_state.history.append({
        "role": "user",
        "content": question
    })

    with st.spinner("Answer prepare pannudhu..."):
        if not st.session_state.ready:
            answer = (
                "Mudhal-la oru PDF upload panni "
                "process pannunga."
            )
        else:
            answer = generate_answer(question)

    st.session_state.history.append({
        "role": "assistant",
        "content": answer
    })

    st.write("### Assistant Response")
    st.write(answer)

    if st.session_state.ready:
        with st.spinner("Voice generate aagudhu..."):
            speech_text = convert_for_speech(answer)

            audio_path = text_to_speech(
                speech_text,
                voice_id
            )

        st.audio(audio_path, format="audio/mp3")

        os.remove(audio_path)

    st.rerun()
