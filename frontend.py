import streamlit as st
import requests
import json

# --- CONFIGURATION ---
BACKEND_URL = "http://127.0.0.1:8000"

# --- UI HELPER FUNCTIONS ---
def show_login_page():
    """Displays the login page with a simulated Google Sign-In."""
    st.title("Welcome to the RAG PDF Assistant")
    st.write("Please sign in to continue.")
    
    # This is a placeholder for a real Google Sign-In button.
    # In a real app, you'd use a library like streamlit-oauth or a custom component
    # to handle the OAuth flow and get the id_token.
    st.info("This is a simulated sign-in. In a real application, a Google Sign-In window would appear.")
    
    # For demonstration purposes, we'll ask the user to paste their Firebase ID token.
    # You can get this from the browser's developer console after a real sign-in.
    id_token = st.text_input("Paste your Firebase ID Token here:", type="password")
    
    if st.button("Sign In"):
        if id_token:
            st.session_state['id_token'] = id_token
            st.rerun()
        else:
            st.error("Please provide a token to sign in.")

def show_main_app():
    """Displays the main application UI after the user has logged in."""
    st.sidebar.header(f"Welcome!")
    if st.sidebar.button("Sign Out"):
        del st.session_state['id_token']
        st.rerun()

    st.title("📄 RAG-based PDF Q&A Assistant")

    # --- PDF Management ---
    with st.sidebar:
        st.header("Your Documents")
        uploaded_file = st.file_uploader("Upload a new PDF", type=['pdf'])
        
        if uploaded_file is not None:
            with st.spinner("Processing PDF... This may take a moment."):
                files = {'file': (uploaded_file.name, uploaded_file.getvalue(), 'application/pdf')}
                data = {'id_token': st.session_state['id_token']}
                try:
                    response = requests.post(f"{BACKEND_URL}/upload_pdf/", files=files, data=data)
                    response.raise_for_status()
                    st.success("PDF uploaded and processed successfully!")
                except requests.exceptions.RequestException as e:
                    st.error(f"Error uploading PDF: {e.response.json()['detail']}")
    
    # --- Document Selection and Q&A ---
    try:
        # Fetch the list of user's PDFs
        pdf_list_response = requests.post(f"{BACKEND_URL}/get_user_pdfs/", json={"id_token": st.session_state['id_token']})
        pdf_list_response.raise_for_status()
        user_pdfs = pdf_list_response.json()

        if not user_pdfs:
            st.info("You haven't uploaded any PDFs yet. Please upload one using the sidebar.")
            return

        pdf_options = {pdf['filename']: pdf['id'] for pdf in user_pdfs}
        selected_pdf_name = st.selectbox("Select a PDF to ask questions about:", options=pdf_options.keys())
        st.session_state['selected_pdf_id'] = pdf_options[selected_pdf_name]
        
        st.success(f"Ready to answer questions about **{selected_pdf_name}**.")
        st.markdown("---")
        
        # --- Chat Interface ---
        if 'messages' not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if query := st.chat_input("Ask a question about the selected document..."):
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)
            
            with st.chat_message("assistant"):
                with st.spinner("Searching for the answer..."):
                    try:
                        qa_payload = {
                            "id_token": st.session_state['id_token'],
                            "pdf_id": st.session_state['selected_pdf_id'],
                            "question": query
                        }
                        response = requests.post(f"{BACKEND_URL}/ask_question/", json=qa_payload)
                        response.raise_for_status()
                        result = response.json()

                        st.markdown(result['answer'])
                        with st.expander("View Sources"):
                            for i, source in enumerate(result['sources']):
                                st.write(f"**Source {i+1} (Page {source['page']}):**")
                                st.info(f"\"{source['content']}\"")
                        
                        st.session_state.messages.append({"role": "assistant", "content": result['answer']})

                    except requests.exceptions.RequestException as e:
                        error_msg = f"Error: {e.response.json()['detail']}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})


    except requests.exceptions.RequestException as e:
        st.error(f"Could not connect to the backend or retrieve documents. Please ensure the backend is running. Details: {e}")


# --- Main Page Logic ---
if 'id_token' not in st.session_state:
    show_login_page()
else:
    show_main_app()
