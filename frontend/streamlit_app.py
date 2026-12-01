
import requests
import streamlit as st


# ==================================================
# CONFIGURATION
# ==================================================

API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT = 120

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
)


# ==================================================
# SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "access_token" not in st.session_state:
    st.session_state.access_token = None

if "user" not in st.session_state:
    st.session_state.user = None


# ==================================================
# API HELPERS
# ==================================================

def get_auth_headers():
    """Return authorization headers for protected endpoints."""

    token = st.session_state.get("access_token")

    if not token:
        return {}

    return {
        "Authorization": f"Bearer {token}"
    }


def handle_api_response(response):
    """Handle expired or invalid authentication."""

    if response.status_code == 401:
        st.session_state.access_token = None
        st.session_state.user = None

        st.warning(
            "Your session has expired. Please log in again."
        )

        st.rerun()

    return response


def login_user(username, password):
    """Authenticate with the FastAPI backend."""

    try:
        response = requests.post(
            f"{API_BASE_URL}/auth/login",
            json={
                "username": username,
                "password": password,
            },
            timeout=REQUEST_TIMEOUT,
        )

        if response.status_code == 200:
            return response.json(), None

        try:
            error = response.json().get(
                "detail",
                "Login failed.",
            )
        except ValueError:
            error = "Login failed."

        return None, error

    except requests.RequestException:
        return None, (
            "Unable to connect to the backend. "
            "Make sure FastAPI is running."
        )


def logout_user():
    """Clear the current user's session."""

    st.session_state.access_token = None
    st.session_state.user = None
    st.session_state.messages = []

    st.rerun()


def get_api_health():
    """Check public backend health endpoint."""

    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=5,
        )

        if response.status_code == 200:
            return response.json()

        return None

    except requests.RequestException:
        return None


def ask_backend(question):
    """Send an authenticated question to FastAPI."""

    try:
        response = requests.post(
            f"{API_BASE_URL}/ask",
            json={"question": question},
            headers=get_auth_headers(),
            timeout=REQUEST_TIMEOUT,
        )

        response = handle_api_response(response)

        if response.status_code == 200:
            return response.json()

        try:
            error = response.json().get(
                "detail",
                "Unable to generate an answer.",
            )
        except ValueError:
            error = "Unable to generate an answer."

        st.error(f"API Error: {error}")

        return None

    except requests.RequestException as error:
        st.error(f"Backend connection error: {error}")
        return None


def upload_document(uploaded_file):
    """Upload a document using authenticated admin access."""

    try:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type,
            )
        }

        response = requests.post(
            f"{API_BASE_URL}/documents/upload",
            files=files,
            headers=get_auth_headers(),
            timeout=REQUEST_TIMEOUT,
        )

        response = handle_api_response(response)

        if response.status_code in (200, 201):
            return response.json()

        try:
            error = response.json().get(
                "detail",
                "Document upload failed.",
            )
        except ValueError:
            error = "Document upload failed."

        st.error(f"Upload Error: {error}")

        return None

    except requests.RequestException as error:
        st.error(f"Upload connection error: {error}")
        return None


def get_documents():
    """Retrieve indexed documents using authentication."""

    try:
        response = requests.get(
            f"{API_BASE_URL}/documents",
            headers=get_auth_headers(),
            timeout=REQUEST_TIMEOUT,
        )

        response = handle_api_response(response)

        if response.status_code == 200:
            return response.json()

        st.error("Unable to retrieve the document library.")

        return None

    except requests.RequestException as error:
        st.error(f"Backend connection error: {error}")
        return None


# ==================================================
# LOGIN SCREEN
# ==================================================

def show_login_page():
    st.title("🤖 Enterprise Knowledge Assistant")

    st.subheader("Sign in to your account")

    st.write(
        "Please enter your account credentials "
        "to access the knowledge assistant."
    )

    with st.form("login_form"):
        username = st.text_input(
            "Username",
            placeholder="Enter your username",
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
        )

        submitted = st.form_submit_button(
            "Login",
            width="stretch",
        )

    if submitted:
        if not username.strip() or not password:
            st.warning("Please enter your username and password.")

        else:
            with st.spinner("Authenticating..."):
                result, error = login_user(
                    username,
                    password,
                )

            if result:
                st.session_state.access_token = (
                    result["access_token"]
                )

                st.session_state.user = result["user"]

                st.success("Login successful!")

                st.rerun()

            else:
                st.error(error)


# ==================================================
# SIDEBAR
# ==================================================

def show_sidebar():
    st.sidebar.title("🤖 Enterprise Knowledge Assistant")

    health = get_api_health()

    if health:
        st.sidebar.success("Backend Connected")
    else:
        st.sidebar.error("Backend Disconnected")

    st.sidebar.divider()

    user = st.session_state.user

    st.sidebar.subheader("Account")

    st.sidebar.write(f"**Username:** {user['username']}")
    st.sidebar.write(f"**Role:** {user['role'].capitalize()}")

    if st.sidebar.button(
        "Logout",
        width="stretch",
    ):
        logout_user()

    st.sidebar.divider()

    pages = [
        "💬 AI Assistant",
        "📁 Document Library",
    ]

    if user["role"] == "admin":
        pages.insert(1, "📤 Upload Documents")
        pages.append("👥 User Management")

    selected_page = st.sidebar.radio(
        "Navigation",
        pages,
    )

    return selected_page


# ==================================================
# AI ASSISTANT
# ==================================================

def show_ai_assistant():
    st.title("💬 AI Assistant")

    st.caption(
        "Ask questions about company policies, SOPs, "
        "employee guidelines and internal documents."
    )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("View Sources"):
                    for source in message["sources"]:
                        st.write(source)

            if message.get("status"):
                st.caption(
                    f"Answer status: {message['status']}"
                )

    # Chat input
    question = st.chat_input(
        "Ask your question..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):
                result = ask_backend(question)

            if result:

                answer = result.get(
                    "answer",
                    "No answer was generated.",
                )

                status = result.get(
                    "status",
                    "unknown",
                )

                sources = result.get(
                    "sources",
                    [],
                )

                st.markdown(answer)

                normalized_status = str(status).upper()

                if normalized_status == "ANSWERED":
                    st.success(f"Status: {status}")

                elif normalized_status == "NEEDS_REVIEW":
                    st.warning(f"Status: {status}")

                else:
                    st.info(f"Status: {status}")

                if sources:
                    with st.expander("View Sources"):
                        for source in sources:
                            st.write(source)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "status": status,
                    "sources": sources,
                })

                with st.expander("Technical Details"):
                    st.write(
                        "**Original Question:**",
                        result.get("question"),
                    )

                    st.write(
                        "**Rewritten Question:**",
                        result.get("rewritten_question"),
                    )

                    st.write(
                        "**Retrieved Chunks:**",
                        result.get("retrieved_count"),
                    )

                    st.write(
                        "**Invalid Citations:**",
                        result.get("invalid_citations"),
                    )


# ==================================================
# DOCUMENT UPLOAD
# ==================================================

def show_upload_page():
    st.title("📤 Upload Documents")

    st.write(
        "Upload company documents to make them searchable "
        "through the AI assistant."
    )

    st.info(
        "Supported formats: PDF and DOCX. "
        "Maximum file size: 20 MB."
    )

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx"],
    )

    if uploaded_file:

        st.write(
            f"**Selected file:** {uploaded_file.name}"
        )

        st.write(
            f"**File size:** "
            f"{uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        if uploaded_file.size > 20 * 1024 * 1024:
            st.error("File exceeds the 20 MB limit.")

        elif st.button(
            "Upload and Process Document",
            width="stretch",
        ):

            with st.spinner(
                "Uploading, processing and indexing document..."
            ):
                result = upload_document(uploaded_file)

            if result:
                st.success(
                    "Document uploaded and indexed successfully!"
                )

                st.json(result)


# ==================================================
# DOCUMENT LIBRARY
# ==================================================

def show_document_library():
    st.title("📁 Document Library")

    st.write(
        "View documents currently indexed in the "
        "knowledge assistant."
    )

    if st.button("Refresh Document Library"):

        with st.spinner("Loading documents..."):
            result = get_documents()

        if result is not None:
            st.session_state.document_library = result

    result = st.session_state.get(
        "document_library"
    )

    if result is None:
        with st.spinner("Loading document library..."):
            result = get_documents()

        if result is not None:
            st.session_state.document_library = result

    if result:

        documents = result.get(
            "documents",
            [],
        )

        st.metric(
            "Total Documents",
            result.get("total_documents", len(documents)),
        )

        if documents:
            st.dataframe(
                documents,
                width="stretch",
                hide_index=True,
            )

        else:
            st.info("No documents have been indexed yet.")


# ==================================================
# USER MANAGEMENT
# ==================================================

def show_user_management():
    st.title("👥 User Management")

    st.write(
        "Create and manage accounts for employees and viewers."
    )

    with st.expander("Create New User", expanded=True):

        with st.form("create_user_form"):

            username = st.text_input(
                "Username",
                max_chars=50,
            )

            password = st.text_input(
                "Temporary Password",
                type="password",
                help="Must contain at least 12 characters.",
            )

            role = st.selectbox(
                "User Role",
                ["employee", "viewer", "admin"],
            )

            submitted = st.form_submit_button(
                "Create User"
            )

        if submitted:

            if not username.strip():
                st.warning("Enter a username.")

            elif len(password) < 12:
                st.warning(
                    "Password must contain at least 12 characters."
                )

            else:
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/users",
                        json={
                            "username": username,
                            "password": password,
                            "role": role,
                        },
                        headers=get_auth_headers(),
                        timeout=REQUEST_TIMEOUT,
                    )

                    response = handle_api_response(response)

                    if response.status_code == 201:
                        st.success("User created successfully.")
                        st.rerun()

                    else:
                        try:
                            error = response.json().get(
                                "detail",
                                "Unable to create user.",
                            )
                        except ValueError:
                            error = "Unable to create user."

                        st.error(error)

                except requests.RequestException as error:
                    st.error(f"Backend connection error: {error}")

    st.divider()

    st.subheader("Registered Users")

    if st.button("Refresh Users") or (
        "users" not in st.session_state
    ):

        try:
            response = requests.get(
                f"{API_BASE_URL}/users",
                headers=get_auth_headers(),
                timeout=REQUEST_TIMEOUT,
            )

            response = handle_api_response(response)

            if response.status_code == 200:
                st.session_state.users = (
                    response.json().get("users", [])
                )
            else:
                st.error("Unable to retrieve users.")

        except requests.RequestException as error:
            st.error(f"Backend connection error: {error}")

    users = st.session_state.get("users", [])

    if users:
        st.dataframe(
            users,
            width="stretch",
            hide_index=True,
        )

        st.subheader("Deactivate User")

        active_users = [
            user for user in users
            if user["is_active"] and user["role"] != "admin"
        ]

        if active_users:

            selected_user = st.selectbox(
                "Select an account",
                active_users,
                format_func=lambda user: (
                    f"{user['username']} ({user['role']})"
                ),
            )

            if st.button("Deactivate Selected User"):

                try:
                    response = requests.patch(
                        f"{API_BASE_URL}/users/"
                        f"{selected_user['id']}/deactivate",
                        headers=get_auth_headers(),
                        timeout=REQUEST_TIMEOUT,
                    )

                    response = handle_api_response(response)

                    if response.status_code == 200:
                        st.success("User deactivated.")
                        st.session_state.pop("users", None)
                        st.rerun()

                    else:
                        st.error("Unable to deactivate this user.")

                except requests.RequestException as error:
                    st.error(f"Backend connection error: {error}")

        else:
            st.info("There are no active non-admin accounts.")

    else:
        st.info("No users found.")


# ==================================================
# APPLICATION ENTRY POINT
# ==================================================

def main():

    if not st.session_state.access_token:
        show_login_page()
        st.stop()

    selected_page = show_sidebar()

    if selected_page == "💬 AI Assistant":
        show_ai_assistant()

    elif selected_page == "📤 Upload Documents":
        if st.session_state.user["role"] == "admin":
            show_upload_page()
        else:
            st.error("You do not have permission to upload documents.")

    elif selected_page == "📁 Document Library":
        show_document_library()

    elif selected_page == "👥 User Management":
        if st.session_state.user["role"] == "admin":
            show_user_management()
        else:
            st.error("Administrator access required.")


if __name__ == "__main__":
    main()
