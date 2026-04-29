import streamlit as st
import os
import uuid
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

load_dotenv()

st.set_page_config(page_title="Chatbot Académico", layout="wide")

# ------------------------
# ESTADOS
# ------------------------
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "conversations" not in st.session_state:
    st.session_state.conversations = []

if "current_chat" not in st.session_state:
    st.session_state.current_chat = []

if "current_file" not in st.session_state:
    st.session_state.current_file = None

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None

# ------------------------
# FUNCIONES
# ------------------------
def generar_pdf(chat):
    file_path = "reporte_chat.pdf"
    c = canvas.Canvas(file_path, pagesize=letter)

    y = 750
    for pregunta, respuesta, _ in chat:
        c.drawString(50, y, f"P: {pregunta}")
        y -= 20

        for linea in respuesta.split("\n"):
            c.drawString(50, y, linea[:90])
            y -= 15

            if y < 50:
                c.showPage()
                y = 750

        y -= 20

    c.save()
    return file_path


def resaltar_texto(texto, palabra):
    if palabra:
        return texto.replace(palabra, f"**:red[{palabra}]**")
    return texto


def guardar_archivos(files, chat_id):
    folder = f"data/{chat_id}"
    os.makedirs(folder, exist_ok=True)

    rutas = []

    for file in files:
        file_path = os.path.join(folder, file.name)
        with open(file_path, "wb") as f:
            f.write(file.read())
        rutas.append(file_path)

    return rutas, folder


def cargar_archivos_desde_folder(folder):
    archivos = []
    for file_name in os.listdir(folder):
        archivos.append(os.path.join(folder, file_name))
    return archivos


# ------------------------
# SIDEBAR
# ------------------------
st.sidebar.title("💬 Historial")

if st.sidebar.button("➕ Nuevo chat"):

    if st.session_state.current_chat:

        if st.session_state.current_chat_id:
            for conv in st.session_state.conversations:
                if conv["id"] == st.session_state.current_chat_id:
                    conv["chat"] = st.session_state.current_chat
                    break
        else:
            new_id = str(uuid.uuid4())
            st.session_state.conversations.append({
                "id": new_id,
                "chat": st.session_state.current_chat,
                "files": st.session_state.current_file,
                "folder": f"data/{new_id}"
            })

    st.session_state.current_chat = []
    st.session_state.current_chat_id = None
    st.session_state.qa_chain = None
    st.session_state.current_file = None

    st.rerun()


# HISTORIAL
for i, conv in enumerate(st.session_state.conversations):

    chat = conv["chat"]

    if chat:
        resumen = chat[0][0][:40]

        if st.sidebar.button(f"🧠 {resumen}", key=f"hist_{i}"):

            st.session_state.current_chat = chat
            st.session_state.current_file = conv.get("files")
            st.session_state.current_chat_id = conv["id"]
            st.session_state.qa_chain = None

            st.rerun()


# ------------------------
# MAIN
# ------------------------
st.title("🤖 Chatbot Académico Inteligente")

uploaded_files = None

# SUBIR ARCHIVOS SOLO SI ES NUEVO CHAT
if st.session_state.current_file is None:

    uploaded_files = st.file_uploader(
        "📄 Sube tus PDFs",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:
        # crear id si no existe
        if not st.session_state.current_chat_id:
            st.session_state.current_chat_id = str(uuid.uuid4())

        rutas, folder = guardar_archivos(uploaded_files, st.session_state.current_chat_id)

        st.session_state.current_file = [f.name for f in uploaded_files]

        # actualizar conversación
        st.session_state.conversations.append({
            "id": st.session_state.current_chat_id,
            "chat": [],
            "files": st.session_state.current_file,
            "folder": folder
        })


# ------------------------
# RECONSTRUIR MODELO
# ------------------------
if st.session_state.current_file and st.session_state.qa_chain is None:

    st.success(f"📄 Documentos: {st.session_state.current_file}")

    # obtener carpeta del chat
    folder = None
    for conv in st.session_state.conversations:
        if conv["id"] == st.session_state.current_chat_id:
            folder = conv.get("folder")
            break

    if not folder or not os.path.exists(folder):
        st.warning("⚠️ No se encontraron archivos asociados a este chat")
        st.stop()

    with st.spinner("Procesando documentos..."):

        all_docs = []
        archivos = cargar_archivos_desde_folder(folder)

        for file_path in archivos:
            loader = PyPDFLoader(file_path)
            docs = loader.load()

            for d in docs:
                d.metadata["source"] = os.path.basename(file_path)

            all_docs.extend(docs)

        splitter = CharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=300
        )

        texts = splitter.split_documents(all_docs)

        embeddings = OpenAIEmbeddings()
        db = FAISS.from_documents(texts, embeddings)

        llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.2)

        prompt_template = """
Eres un analista experto en revisión documental.

Responde de forma:
- Muy detallada
- Analítica
- Explicativa

Incluye contexto y explicación clara.

Pregunta: {question}
Contexto: {context}

Respuesta:
"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        qa = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=db.as_retriever(search_kwargs={"k": 5}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )

        st.session_state.qa_chain = qa


# ------------------------
# CHAT
# ------------------------
if st.session_state.qa_chain:

    query = st.chat_input("Escribe tu pregunta...")

    if query:
        with st.spinner("Pensando..."):
            result = st.session_state.qa_chain(query)

        respuesta = result["result"]
        fuentes = result["source_documents"]

        if not st.session_state.current_chat or st.session_state.current_chat[-1][0] != query:
            st.session_state.current_chat.append((query, respuesta, fuentes))

    for q, r, f in st.session_state.current_chat:

        with st.chat_message("user"):
            st.write(q)

        with st.chat_message("assistant"):
            st.write(r)

            with st.expander("📄 Ver fuentes"):
                for doc in f:
                    contenido = doc.page_content[:400]
                    contenido = resaltar_texto(contenido, q.split()[0])

                    st.write(f"📄 {doc.metadata.get('source')} - Página {doc.metadata.get('page')}")
                    st.write(contenido)


# ------------------------
# EXPORTAR PDF
# ------------------------
if st.session_state.current_chat:

    if st.button("📄 Exportar conversación a PDF"):

        pdf_path = generar_pdf(st.session_state.current_chat)

        with open(pdf_path, "rb") as f:
            st.download_button(
                label="⬇️ Descargar PDF",
                data=f,
                file_name="chat.pdf",
                mime="application/pdf"
            )