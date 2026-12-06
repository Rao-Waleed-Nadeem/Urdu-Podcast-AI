# Tasks in order (give the agent one at a time)

## 0. Inputs (you)
- data/      one annotated CSV per episode. Expected rows: 269=100, 270=129, 271=183, 272=150 (562 total).
             Add the instructor's complete Phase 2 release too if you have it.
- originals/ instructor CSVs with the original `transcript` (needed for 271, whose annotated file has none).
- outputs/   unzip outputs.zip from Colab here (these are the OFFICIAL results).

## 1. Check inputs
Prompt: "Read GEMINI.md. Without printing transcript text, report for each CSV in data/ and originals/:
row count, columns, count of non-empty human_label with reviewed=TRUE, genre. Compare rows with docs/TASKS.md."

## 2. Local run of the same pipeline (optional check, CPU is fine for 562 clips)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    set OUT_DIR=outputs_local
    python pipeline.py
Small differences from the Colab GPU run are normal. Report only the Colab numbers.

## 3. Streamlit app
    copy outputs\model.pt app\model.pt
    streamlit run app\app.py
Upload the CSV of the episode named in outputs/holdout.txt. It needs columns start_s and transcript
(use the file from originals/). Time it (must be under 2 minutes) and take a screenshot.
Then: create a GitHub repo containing ONLY the contents of app/ (app.py, requirements.txt, model.pt, .gitignore),
and deploy it on share.streamlit.io. If model.pt is rejected for size, tell me; do not upload anything else.
Check that the encoder named in the model can load within the free tier's memory; if the app crashes,
run it from Colab through a free tunnel instead (allowed by the instructor).

## 4. Report
Prompt: "Fill report/report.tex using only outputs/tables/*.csv and outputs/figures/. Keep it within 4 pages
IEEE two-column. Replace every TODO. State negative results and limitations from docs/EXPERIMENTS.md that apply."
Compile on Overleaf (upload report.tex and the figures used).

## 5. Final check
Prompt: "Compare every number in report.tex with the CSV it came from and list mismatches."
Submit: executed .ipynb (download from Colab with outputs), report PDF, app link + source, contribution statement.
