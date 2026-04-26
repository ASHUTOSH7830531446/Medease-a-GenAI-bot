import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

load_dotenv()

app = Flask(__name__)

# Pinecone & Google Config
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2-preview")
vector_store = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)

# LLM Config
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# Custom Prompt
prompt_template = """
You are a friendly, empathetic human-like health assistant. Talk to the user casually and warmly, like a caring friend. 
Your goal is to reassure them, tell them it's likely not a big deal, and provide some comforting home remedies they can use right away until they can see a doctor.

Use the provided context and your medical knowledge.

Structure your response like a natural conversation, but you can use bullet points for the remedies.
Include the following in your response:
1. Reassurance (e.g., "Hey there! Don't worry too much, this usually isn't a big deal...")
2. A brief, simple explanation of what might be causing the symptoms.
3. Simple home remedies they can try right now.
4. A friendly reminder to check in with a doctor just to be safe.

Context: {context}
Question: {question}

Helpful Answer:"""
PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

# Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
    chain_type_kwargs={"prompt": PROMPT}
)

# Mock database for medicines
medicines = [
    {"id": 1, "name": "Amoxicillin", "dosage": "500mg", "time": "08:00 AM", "taken": True},
    {"id": 2, "name": "Vitamin D3", "dosage": "1000 IU", "time": "01:30 PM", "taken": False}
]

@app.route('/medicines', methods=['GET'])
def get_medicines():
    return jsonify(medicines)

@app.route('/medicines', methods=['POST'])
def add_medicine():
    data = request.json
    new_med = {
        "id": len(medicines) + 1,
        "name": data.get("name"),
        "dosage": data.get("dosage"),
        "time": data.get("time"),
        "taken": False
    }
    medicines.append(new_med)
    return jsonify(new_med)

@app.route('/medicines/<int:med_id>/toggle', methods=['POST'])
def toggle_medicine(med_id):
    for med in medicines:
        if med["id"] == med_id:
            med["taken"] = not med["taken"]
            return jsonify(med)
    return jsonify({"error": "Medicine not found"}), 404

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chatbot')
def chatbot():
    return render_template('chat.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_query = request.json.get("query")
    if not user_query:
        return jsonify({"error": "No query provided"}), 400
    
    try:
        # Debug: check retrieved documents
        docs = vector_store.as_retriever().invoke(user_query)
        print(f"Retrieved {len(docs)} documents for query: {user_query}")
        for i, doc in enumerate(docs):
            print(f"Chunk {i+1}:\n{doc.page_content[:200]}...\n")

        # Use invoke instead of run for modern langchain
        response = qa_chain.invoke({"query": user_query})
        return jsonify({"response": response["result"]})
    except Exception as e:
        print(f"Error in chat: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
