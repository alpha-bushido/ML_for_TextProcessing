#store model
import joblib
joblib.dump(model, 'model.pkl')
joblib.dump(cv, "vectorizer.pkl")

vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("model.pkl")

X_emb = vectorizer.transform(["murder she wrote"])
pred = model.predict(X_emb)
print(pred)
