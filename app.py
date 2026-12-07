import gradio as gr
import joblib
from sentence_transformers import SentenceTransformer

# Load both models once at startup (outside predict) for fast responses
model = joblib.load("model.pkl")
bert_model = SentenceTransformer("bert-base-nli-mean-tokens")

def predict(headline):
    if not headline or not headline.strip():
        return "Please enter a headline."
    X_emb = bert_model.encode([headline])
    pred = model.predict(X_emb)
    return str(pred[0])

iface = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="News Headline", placeholder="Enter a headline..."),
    outputs=gr.Textbox(label="Predicted Category"),
)

iface.launch(server_name="0.0.0.0")
