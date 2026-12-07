import gradio as gr
import joblib
import os

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict(headline):
  X_emb = vectorizer.transform([headline])
  pred = model.predict(X_emb)
  return pred[0]

iface = gr.Interface(fn=predict, inputs="text", outputs="text")
iface.launch(server_name="0.0.0.0")
