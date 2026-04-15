# Forest Fire DC Predictor

Polished Flask web app for predicting Drought Code (DC) using a trained ridge regression model.

## Features

- Premium dashboard-style UI with stronger visual hierarchy and responsive layout
- Preset scenarios for fast demos and classroom walkthroughs
- Result interpretation that turns the raw prediction into a readable risk band
- Grouped inputs with supporting hints for better user guidance
- Model and scaler loading from `models/ridge.pkl` and `models/scaler.pkl`

## Project Structure

```
app.py
wsgi.py
Procfile
requirements.txt
models/
templates/
static/
```

## Local Setup (Windows / PowerShell)

1. Create and activate virtual environment:

	```powershell
	python -m venv .venv
	.\.venv\Scripts\Activate.ps1
	```

2. Install dependencies:

	```powershell
	pip install -r requirements.txt
	```

3. Run app:

	```powershell
	python app.py
	```

4. Open in browser:

	```
	http://127.0.0.1:5001
	```

## Demo Tips

- Use the preset scenario cards to instantly compare dry, balanced, and post-rain conditions.
- The right-side panels explain how to read the result, which helps in live presentations.
- If you want a stronger class demo, start with the "Heatwave ridge" preset and explain how the inputs drive the output.

## Hosting

- Generic Python hosts (Render, Railway, Fly.io, etc.) can use:

  - `Procfile` -> `web: gunicorn wsgi:app`
  - `requirements.txt` for dependencies

- Elastic Beanstalk can use `.ebextensions/python.config` with `WSGIPath: wsgi:app`.

## Notes

- Keep model files in `models/`.
- App expects exactly these artifacts:
  - `models/ridge.pkl`
  - `models/scaler.pkl`
