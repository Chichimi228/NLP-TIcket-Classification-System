# TicketFlow

Place the extracted `ticket_classifier_adapted` model folder next to `app.py`. It must contain the Hugging Face model weights, config.json and tokenizer files saved in Colab.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

On Windows PowerShell activate with `venv\Scripts\Activate.ps1` instead. Open http://127.0.0.1:5000.

The model is not bundled. The Human-in-the-loop tab is a UI preview only; no feedback is saved. Scores are uncalibrated softmax outputs.
