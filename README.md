# Pakistan Privatisation Ordinance RAG Assistant (Streamlit)

A document-grounded conversational RAG app based on the uploaded notebook
`Pakistan_Privatisation_Ordinance_RAG_Groq(1).ipynb`, adapted from Gradio to Streamlit.

## Files to upload to GitHub

Upload the contents of this folder to the **root** of your GitHub repository:

- `app.py` — Streamlit application
- `requirements.txt` — Python dependencies
- `.gitignore` — excludes secrets, caches and local Chroma files
- `banned_words.txt` — optional restricted-word list
- `knowledge_base/` — fixed source documents bundled by the repository owner; app users cannot upload files

## 1. Bundle the source documents (owner only)

The notebook describes four supplied formats of the same Ordinance (PDF, DOCX, TXT and CSV), but those source documents were **not included with the uploaded notebook**.

Before deploying, the repository owner must add the source documents to `knowledge_base/` in GitHub. The deployed app has **no document uploader**: visitors can only ask questions about the bundled knowledge base.

Supported bundled file types: PDF, DOCX, TXT, MD and CSV. Do not commit confidential documents to a public repository.

## 2. Add your Groq API key in Streamlit

1. Deploy the GitHub repository to Streamlit Community Cloud.
2. In the app's settings, open **Secrets**.
3. Add this TOML entry (replace the value with your own key):

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

Never put your real API key in `app.py`, `requirements.txt`, or a public GitHub commit.

The model defaults to `openai/gpt-oss-120b`, matching the notebook. If your Groq account does not provide it or it is retired, change the model field in the app sidebar to a currently available Groq model.

## 3. Deploy on Streamlit Community Cloud

1. Push these files to GitHub.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Click **Create app** and select your repository, branch, and `app.py`.
4. Deploy, then add `GROQ_API_KEY` in the app's Secrets settings.
5. Open the app and click **Index / Rebuild Knowledge Base** to index the bundled documents, then ask a question.

## Notes

- The embedding model `sentence-transformers/all-MiniLM-L6-v2` downloads on first run; initial startup can take several minutes and needs enough memory.
- Streamlit Cloud's local filesystem is ephemeral. The app rebuilds the Chroma index when you click the index button; re-index after a restart if the collection is empty.
- The app answers only from retrieved excerpts and abstains when it finds no qualifying evidence. Retrieval threshold may need tuning.
- This is a legal-information coursework/demo tool, not legal advice.
