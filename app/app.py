"""Dashboard of the petition moderation assistant (Streamlit).

Run from the repository folder:
  .venv\\Scripts\\python.exe -m streamlit run app\\app.py

Pages: Moderation queue, Petition detail, Try a petition, Results, About.
It calls the same code as the command line (src/pipeline.py), so it gives the same suggestions.
Everything runs on this computer, and the moderator makes every decision.
"""
import hashlib
import html
import re
import sys
from datetime import date
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import SITE, Assistant, write_queue      # noqa: E402  (imported after the path is set)
from preprocess import CLASSES, clean_text            # noqa: E402

DATA, MODELS, REPORTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"
FIGURES = REPORTS / "figures"
EXAMPLE = REPORTS / "example_input.csv"
PAGES = ["Moderation queue", "Petition detail", "Try a petition", "Results", "About"]
DECISIONS = ["not decided yet", "publish", "reject: duplicate", "reject: irrelevant", "reject: no-action",
             "reject: honours", "reject: already-happening", "reject: local", "reject: other reason"]

# One colour per outcome, always shown next to its name (never colour alone).
CLASS_COLOURS = {"published": "green", "duplicate": "orange", "irrelevant": "blue", "no-action": "violet",
                 "honours": "yellow", "already-happening": "gray", "local": "red"}
TINTS = {"green": "#dcfce7", "orange": "#ffedd5", "blue": "#dbeafe", "violet": "#ede9fe", "yellow": "#fef9c3",
         "gray": "#f1f5f9", "red": "#fee2e2"}               # light backgrounds for the table cells
HIGHLIGHT = "background-color: #fff4ce"                    # the final model's row in the results tables

# Three new petitions for the Try page (the same ones as in notebook 11).
EXAMPLES = {
    "TV licence": ("Ban the TV licence fee",
                   "The BBC licence fee is unfair and should be scrapped. People should choose what they pay for."),
    "Bus station in Lincoln": ("Build a new bus station in Lincoln",
                               "Our town needs a modern bus station; the old one is falling apart."),
    "Cost of living": ("Do something about the cost of living", "Everything is too expensive and people are struggling."),
}


# ---------- loading (once per app start; Streamlit keeps the result in memory) ----------

@st.cache_resource(show_spinner="Loading the models and the candidate petitions (about 40 s, only once)...")
def load_assistant():
    return Assistant()


@st.cache_resource(show_spinner=False)
def load_candidate_texts():
    """The three cleaned fields of every published petition, to show a candidate next to the petition."""
    columns = ["id", "action", "background", "additional_details"]
    texts = pd.read_parquet(DATA / "petitions.parquet", columns=columns, filters=[("label", "==", "published")])
    return texts.set_index("id")


@st.cache_resource(show_spinner="Loading the baseline TF-IDF words (only once)...")
def load_word_model():
    """Word part of the baseline TF-IDF + SVM model (05): the word vectorizer and its SVM weights per class."""
    saved = joblib.load(MODELS / "tfidf_svc" / "model.joblib")
    assert saved["classes"] == CLASSES and list(saved["svc"].classes_) == list(range(len(CLASSES)))
    word = saved["word_vectorizer"]
    weights = saved["svc"].coef_[:, :len(word.vocabulary_)].copy()   # the word columns come first (05)
    return word, weights                                              # the char part is not kept


@st.cache_data(show_spinner=False)
def judge(data, name):
    """Read an uploaded CSV / Excel file and run the pipeline on it (cached per file)."""
    frame = pd.read_csv(BytesIO(data), encoding="utf-8-sig") if name.lower().endswith(".csv") else pd.read_excel(BytesIO(data))
    results, candidates = load_assistant().run(frame)
    return frame, results, candidates


# ---------- small helpers ----------

def petition_fields(row):
    """The three cleaned text fields of one input row."""
    return {field: clean_text(row.get(field)) for field in ("action", "background", "additional_details")}


def describe(result):
    """'#773103 · title', or 'row 3 · title' when the input has no id."""
    name = f"row {result['input_row']}" if pd.isna(result["id"]) else f"#{result['id']}"
    return f"{name} · {result['title']}"


def top_words(text, label, k=8):
    """Words of this text that push the baseline SVM most towards label: tf-idf value x SVM weight.

    Terms with a common word ("in", "the", "for") are left out of the list; the model itself uses them.
    """
    word, weights = load_word_model()
    x = word.transform([text])                               # one row, only the words of this text
    contribution = x.data * weights[CLASSES.index(label), x.indices]
    names = {word.vocabulary_[t]: t for t in word.build_analyzer()(text) if t in word.vocabulary_}
    terms = [names[x.indices[i]] for i in np.argsort(-contribution) if contribution[i] > 0]
    return [t for t in terms if all(w not in ENGLISH_STOP_WORDS for w in t.split())][:k]


def content_words(text):
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 1 and w not in ENGLISH_STOP_WORDS}


def marked_html(fields, shared):
    """The petition as HTML, with the words it shares with the other petition marked."""
    def mark(text):
        pieces = re.split(r"(\w+)", text)                      # words and the text between them
        return "".join(f"<mark>{html.escape(p)}</mark>" if p.lower() in shared else html.escape(p) for p in pieces)
    paragraphs = [f"<p><b>{mark(fields['action'])}</b></p>", f"<p>{mark(fields['background'])}</p>"]
    if fields["additional_details"]:
        paragraphs.append(f"<p>{mark(fields['additional_details'])}</p>")
    return "<div style='line-height:1.5'>" + "".join(paragraphs) + "</div>"


def tint(outcome):
    """Styler: the light background of an outcome's colour."""
    return f"background-color: {TINTS[CLASS_COLOURS[outcome]]}" if outcome in CLASS_COLOURS else ""


def highlight(table, column, word):
    """Styler for a results table: 4 decimals, empty cells blank, the rows whose column contains word highlighted."""
    def colour(row):
        return [HIGHLIGHT if word in str(row[column]) else ""] * len(row)
    return table.style.apply(colour, axis=1).format(precision=4, na_rep="")


def percent_bar(tip=None):
    return st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100, help=tip)   # values 0-100


def decision_text(decision):
    if not decision:
        return ""
    text = decision["decision"]
    if decision["decision"] == "reject: duplicate" and decision["duplicate_of"]:
        text += f" of {decision['duplicate_of']}"
    return f"{text} ({decision['note']})" if decision["note"] else text


def next_undecided(rows, row, decisions):
    """The next petition in queue order without a decision (after this one, wrapping round); None if there is none."""
    start = rows.index(row)
    for other in rows[start + 1:] + rows[:start]:
        if other not in decisions:
            return other
    return None


# ---------- callbacks: they run before the page is drawn again, so they may change what a widget shows ----------

def open_detail(row):
    st.session_state.page = "Petition detail"
    st.session_state.detail_row = row


def open_selected(key, rows):
    """Queue table: a click on a row's box opens that petition on the Petition detail page."""
    selected = st.session_state[key]["selection"]["rows"]
    if selected:
        st.session_state.queue_version += 1      # the next queue table starts with nothing selected
        open_detail(rows[selected[0]])


def go_to(row):
    st.session_state.detail_row = row


def save_decision(row, decisions, key, rows=None):
    """Decision form: store the moderator's decision; with rows, move on to the next undecided petition."""
    choice = st.session_state[f"choice_{key}"]
    if choice == DECISIONS[0]:
        decisions.pop(row, None)
    else:
        decisions[row] = {"decision": choice, "duplicate_of": st.session_state[f"dup_{key}"],
                          "note": st.session_state[f"note_{key}"].strip()}
    st.session_state.flash = f"Saved: {decision_text(decisions.get(row)) or 'not decided yet'}"
    if rows is not None:
        following = next_undecided(rows, row, decisions)
        if following is not None:
            st.session_state.detail_row = following
        elif len(decisions) == len(rows):
            st.session_state.flash += ". Every petition has a decision: download the Excel queue."


def mark_duplicate(row, decisions, key, target):
    """'Reject as duplicate of #...' button: the same decision as the form, in one click."""
    note = decisions.get(row, {}).get("note", "")
    decisions[row] = {"decision": "reject: duplicate", "duplicate_of": target, "note": note}
    st.session_state[f"choice_{key}"] = "reject: duplicate"     # the form shows the new decision too
    st.session_state[f"dup_{key}"] = target
    st.session_state.flash = f"Saved: reject: duplicate of {target}"


def fill_example(name):
    st.session_state.try_action, st.session_state.try_background = EXAMPLES[name]
    st.session_state.try_details = ""
    st.session_state.pop("tried", None)          # the old result belongs to another text


# ---------- the parts of a petition's page (Petition detail and Try a petition) ----------

def show_suggestion(result, threshold):
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        predicted = result["predicted"]
        st.markdown(f"### Suggestion: :{CLASS_COLOURS[predicted]}-badge[{predicted}]")
        if result["needs_review"]:
            st.warning(f"Needs review: confidence {result['confidence']:.0%} is below {threshold:.0%}.")
        else:
            st.success(f"Confident: {result['confidence']:.0%} (review threshold {threshold:.0%}).")
        st.write(result["reason"])
        st.caption(f"Second choice: {result['second_choice']} ({result['second_probability']:.0%}).")
        words = top_words(result["text"], predicted)
        st.markdown(f"**Words behind the suggestion** (baseline TF-IDF model): {' · '.join(words) if words else 'none'}",
                    help="Words of this petition that the baseline TF-IDF + SVM model links most with the suggested "
                         "outcome. The final model is a transformer, which has no word weights to show.")
    with right:
        probabilities = pd.DataFrame({"outcome": CLASSES, "probability": [100 * result[f"p_{c}"] for c in CLASSES]})
        probabilities = probabilities.sort_values("probability", ascending=False)
        st.dataframe(probabilities.style.map(tint, subset=["outcome"]).format({"probability": "{:.0f}%"}),
                     hide_index=True, column_config={"probability": percent_bar(
                         "Final model: DistilRoBERTa, temperature scaling, then the fusion model with the 4 "
                         "similarity features. The 7 probabilities add up to 100%.")})
        st.caption(f"Compared with {int(result['pool_size']):,} petitions open on {result['decision_time']:%d %b %Y}.")


def show_candidates(own, found, key, decide=None):
    """The 5 possible duplicates, one of them next to the petition. decide=(row, decisions) adds the reject button."""
    st.subheader("Possible duplicates")
    if found.empty:
        st.info("No open petition to compare with at this time.")
        return
    st.caption("Open published petitions at the petition's time, best first (hybrid score).")
    found = found.sort_values("rank")
    labels = {int(r.rank): f"{r.rank} · #{r.candidate_id} · {r.similarity:.2f} · {r.candidate_title}"
              for r in found.itertuples()}
    rank = st.radio("Compare with", list(labels), format_func=labels.get, key=f"pick_{key}",
                    help="Rank · petition id · similarity · title. Similarity is the cosine of the MiniLM sentence "
                         "vectors, from 0 to 1; higher means closer in meaning.")
    chosen = found[found["rank"] == rank].iloc[0]
    target = int(chosen["candidate_id"])
    other = load_candidate_texts().loc[target].to_dict()
    other = {field: other[field] if isinstance(other[field], str) else "" for field in other}
    shared = content_words(" ".join(own.values())) & content_words(" ".join(other.values()))

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**This petition**")
        st.html(marked_html(own, shared))
    with right, st.container(border=True):
        st.markdown(f"**Candidate {rank}: #{target}** · similarity {chosen['similarity']:.2f}")
        st.html(marked_html(other, shared))
        with st.container(horizontal=True):
            if decide is not None:
                row, decisions = decide
                st.button(f"Reject as duplicate of #{target}", type="primary", key=f"isdup_{key}",
                          on_click=mark_duplicate, args=(row, decisions, key, f"#{target}"))
            st.link_button("Open on the petitions site", SITE + str(target))
    st.caption("Marked words appear in both petitions (common words such as 'the' are left out).")


def decision_box(row, found, decisions, rows, key):
    st.subheader("Moderator decision")
    saved = decisions.get(row)
    st.caption(f"Saved: {decision_text(saved)}" if saved else "Not decided yet.")
    duplicates = [f"#{i}" for i in found.sort_values("rank")["candidate_id"]] + ["another petition"]
    # The form starts from the saved decision (or "not decided yet", not from the suggestion: the moderator decides).
    st.session_state.setdefault(f"choice_{key}", saved["decision"] if saved else DECISIONS[0])
    st.session_state.setdefault(f"dup_{key}", saved["duplicate_of"] if saved else duplicates[0])
    st.session_state.setdefault(f"note_{key}", saved["note"] if saved else "")
    with st.form(f"decision_{key}"):
        st.selectbox("Decision", DECISIONS, key=f"choice_{key}")
        st.selectbox("Duplicate of (only used for 'reject: duplicate')", duplicates, key=f"dup_{key}")
        st.text_input("Note (optional)", key=f"note_{key}")
        with st.container(horizontal=True):
            st.form_submit_button("Save", on_click=save_decision, args=(row, decisions, key))
            st.form_submit_button("Save and go to the next petition", type="primary",
                                  on_click=save_decision, args=(row, decisions, key, rows))
    st.caption("Decisions are kept only while this browser tab is open: download the Excel queue on the "
               "Moderation queue page to keep them.")


# ---------- pages ----------

def queue_page(assistant, results, candidates, name, decisions):
    st.title("Moderation queue")
    st.caption(f"{name} · {len(results):,} petitions, least confident first. "
               "Click the box at the left of a row to open the petition.")
    review = int(results["needs_review"].sum())
    cells = st.columns(5)
    cells[0].metric("Petitions", f"{len(results):,}")
    cells[1].metric("Need review", f"{review:,} ({review / len(results):.0%})",
                    help=f"Confidence below {assistant.threshold:.0%}: the moderator should look closely.")
    cells[2].metric("Suggested published", int((results["predicted"] == "published").sum()))
    cells[3].metric("Suggested duplicate", int((results["predicted"] == "duplicate").sum()))
    cells[4].metric("Decided", f"{len(decisions)} of {len(results)}", help="Petitions with a saved moderator decision.")

    left, right = st.columns([1, 3])
    review_only = left.checkbox("Needs review only")
    chosen = right.multiselect("Suggestion", CLASSES, placeholder="all suggestions")

    best = candidates[candidates["rank"] == 1].set_index("input_row")
    queue = results.sort_values("confidence", kind="stable")
    if review_only:
        queue = queue[queue["needs_review"]]
    if chosen:
        queue = queue[queue["predicted"].isin(chosen)]
    table = pd.DataFrame({
        "row": queue["input_row"], "id": queue["id"].astype("string").fillna(""),      # blank, not "None", when missing
        "title": queue["title"], "suggestion": queue["predicted"],
        "confidence": 100 * queue["confidence"], "review": np.where(queue["needs_review"], "⚠ yes", ""),
        "second choice": [f"{c} ({p:.0%})" for c, p in zip(queue["second_choice"], queue["second_probability"])],
        "best duplicate": [f"#{best.loc[r, 'candidate_id']} ({best.loc[r, 'similarity']:.2f})" if r in best.index else ""
                           for r in queue["input_row"]],
        "decision": [decision_text(decisions.get(r)) for r in queue["input_row"]]})
    rows = table["row"].tolist()
    shown = [c for c in table.columns if c != "row" or (table["id"] == "").any()]   # "row" only when ids are missing
    styled = table.style.map(tint, subset=["suggestion"]).format({"confidence": "{:.0f}%"})
    key = f"queue_table_{st.session_state.setdefault('queue_version', 0)}"
    st.dataframe(styled, hide_index=True, column_order=shown, key=key, selection_mode="single-row",
                 on_select=lambda: open_selected(key, rows), height=min(40 + 35 * len(table), 565),
                 column_config={
                     "title": st.column_config.TextColumn(width=270, help="Open the petition to read all of it."),
                     "suggestion": st.column_config.TextColumn(help="The outcome the assistant suggests."),
                     "confidence": percent_bar(f"Probability of the suggestion; below {assistant.threshold:.0%} "
                                               "the petition needs review."),
                     "second choice": st.column_config.TextColumn(help="The next most likely outcome."),
                     "best duplicate": st.column_config.TextColumn(
                         help="The open petition ranked first as a possible duplicate, with its similarity (0 to 1)."),
                     "decision": st.column_config.TextColumn(help="The moderator's saved decision."),
                 })

    excel = BytesIO()
    write_queue(results, candidates, excel, assistant.about(), {r: decision_text(d) for r, d in decisions.items()})
    st.download_button("Download the Excel queue", excel.getvalue(), file_name="moderation_queue.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.caption("Decisions are kept only while this browser tab is open: download the Excel queue to keep them.")


def detail_page(assistant, frame, results, candidates, decisions, file_key):
    st.title("Petition detail")
    if "flash" in st.session_state:
        st.toast(st.session_state.pop("flash"))
    by_row = results.set_index("input_row", drop=False)
    rows = results.sort_values("confidence", kind="stable")["input_row"].tolist()      # the queue order
    if st.session_state.get("detail_row") not in rows:
        st.session_state.detail_row = rows[0]
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    row = left.selectbox("Petition (least confident first)", rows, key="detail_row",
                         format_func=lambda r: describe(by_row.loc[r]))
    following = next_undecided(rows, row, decisions)
    right.button("Next undecided →", on_click=go_to, args=(following,), disabled=following is None, width="stretch")
    st.caption(f"Decided {len(decisions)} of {len(rows)}.")

    result = by_row.loc[row]
    own = petition_fields(frame.iloc[row - 1])                 # input_row counts the file's rows from 1
    found = candidates[candidates["input_row"] == row]
    key = f"{file_key}_{row}"
    show_suggestion(result, assistant.threshold)
    show_candidates(own, found, key, decide=(row, decisions))
    decision_box(row, found, decisions, rows, key)


def try_page(assistant):
    st.title("Try a petition")
    st.caption("Write a new petition as on the petitions site, or load an example. The assistant compares it with "
               f"the petitions that were open on the chosen day; the data ends on {assistant.snapshot_time:%d %b %Y}.")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("Examples:")
        for name in EXAMPLES:
            st.button(name, on_click=fill_example, args=(name,))
    with st.form("try"):
        action = st.text_input("What do you want us to do? (title)", max_chars=80, key="try_action")
        background = st.text_area("Why should we do it? (background)", max_chars=300, key="try_background")
        details = st.text_area("Additional details (optional)", max_chars=800, key="try_details")
        day = st.date_input("Compare with the petitions open on", value=assistant.snapshot_time.date(),
                            min_value=date(2015, 7, 20), max_value=assistant.snapshot_time.date())
        checked = st.form_submit_button("Check", type="primary")
    if checked:
        if not action.strip() or not background.strip():
            st.error("Please write a title and a background.")
        else:
            as_of = min(pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1), assistant.snapshot_time)   # end of that day
            frame = pd.DataFrame({"action": [action], "background": [background], "additional_details": [details]})
            with st.spinner("Checking..."):
                results, candidates = assistant.run(frame, as_of=as_of)
            st.session_state.tried = (frame, results, candidates)
    if "tried" in st.session_state:
        frame, results, candidates = st.session_state.tried
        show_suggestion(results.iloc[0], assistant.threshold)
        show_candidates(petition_fields(frame.iloc[0]), candidates, key="try")


def results_page():
    st.title("Results")
    per_class = pd.read_csv(REPORTS / "test_per_class.csv", index_col=0)
    st.caption(f"Test set: {per_class['petitions'].sum():,} petitions decided from 1 Jan to 31 Aug 2026, used once "
               "(notebook 09). All settings were frozen on the validation set before.")

    classification = pd.read_csv(REPORTS / "test_classification.csv")
    retrieval = pd.read_csv(REPORTS / "test_retrieval.csv")
    coverage = pd.read_csv(REPORTS / "test_coverage.csv").set_index("threshold")
    model = classification.set_index("model")
    final, baseline = model.loc["DistilRoBERTa, fusion + similarity (final)"], model.loc["TF-IDF + SVM"]
    search = retrieval[retrieval["pool"] == "open"].set_index("method")
    at = coverage.loc[0.75]
    cells = st.columns(4)
    cells[0].metric("Macro-F1, final model", f"{final['macro_f1']:.4f}", f"TF-IDF + SVM baseline: {baseline['macro_f1']:.4f}",
                    delta_color="off", delta_arrow="off", border=True,
                    help="Mean F1 of the 7 classes, so the small classes count as much as the big ones.")
    cells[1].metric("Accuracy, final model", f"{final['accuracy']:.1%}", f"baseline: {baseline['accuracy']:.1%}",
                    delta_color="off", delta_arrow="off", border=True)
    cells[2].metric("Duplicate search, Recall@5", f"{search.loc['hybrid', 'recall@5']:.3f}",
                    f"BM25 baseline: {search.loc['bm25', 'recall@5']:.3f}", delta_color="off", delta_arrow="off",
                    border=True, help="Share of duplicates whose original petition is among the 5 shown.")
    cells[3].metric("Correct when not flagged", f"{at['accuracy if not flagged']:.1%}",
                    f"{at['not flagged']:.1%} of petitions not flagged", delta_color="off", delta_arrow="off",
                    border=True, help="With the review threshold 0.75.")

    tabs = st.tabs(["Classification", "Duplicate search", "Confidence and review", "Out-of-scope", "Errors",
                    "Architecture"])
    with tabs[0]:
        st.markdown("Macro-F1 = the mean F1 of the 7 classes. The final model's row is highlighted.")
        names = {"macro_f1": "macro-F1", "95% CI": "macro-F1 95% CI", "duplicate_f1": "duplicate F1",
                 "accept_vs_reject_f1": "accept-vs-reject F1", "ece": "ECE", "validation_macro_f1": "validation macro-F1"}
        table = classification.rename(columns=names)
        table["ECE"] = table["ECE"].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")   # no ECE for the raw models
        st.dataframe(highlight(table, "model", "final"), hide_index=True)
        st.markdown("**Similarity features (2×2): macro-F1 with text only and with the 4 similarity features**")
        st.dataframe(pd.read_csv(REPORTS / "test_two_by_two.csv", index_col=0).style.format(precision=4))
        st.markdown("**F1 per class**")
        st.dataframe(per_class.style.format(precision=4))
        st.markdown("**McNemar tests** (petitions only the first / only the second model gets right)")
        mcnemar = pd.read_csv(REPORTS / "test_mcnemar.csv").rename(columns={"p_value": "p-value"})
        mcnemar["p-value"] = mcnemar["p-value"].map("{:.1e}".format)          # 6.3e-50 instead of 50 zeros
        st.dataframe(mcnemar, hide_index=True)
        st.image(str(FIGURES / "confusion_test.png"), width=700)
    with tabs[1]:
        methods = {"bm25": "BM25 (baseline)", "minilm": "MiniLM", "mpnet": "mpnet", "hybrid": "hybrid (final)"}
        names = {"recall@1": "Recall@1", "recall@5": "Recall@5", "recall@10": "Recall@10", "mrr": "MRR",
                 "recall@5 95% CI": "Recall@5 95% CI", "mrr 95% CI": "MRR 95% CI"}
        table = retrieval.rename(columns=names).replace({"method": methods})
        st.markdown("**Open pool** (the petitions open at the decision time; what the moderator searches)")
        st.dataframe(highlight(table[table["pool"] == "open"].drop(columns="pool"), "method", "final"), hide_index=True)
        st.markdown("**Stress test**: every published petition opened by then")
        st.dataframe(highlight(table[table["pool"] == "stress"].drop(columns="pool"), "method", "final"), hide_index=True)
    with tabs[2]:
        st.markdown(f"With the review threshold 0.75, **{at['not flagged']:.1%}** of the test petitions are not "
                    f"flagged, and **{at['accuracy if not flagged']:.1%}** of those suggestions are correct.")
        calibration = pd.read_csv(REPORTS / "test_calibration.csv").rename(columns={"ece": "ECE"})
        st.dataframe(highlight(calibration, "model", "final"), hide_index=True)
        left, right = st.columns(2)
        left.image(str(FIGURES / "reliability_test.png"), width="stretch")
        right.image(str(FIGURES / "coverage_accuracy_test.png"), width="stretch")
    with tabs[3]:
        table = pd.read_csv(REPORTS / "test_out_of_scope.csv", index_col=0)
        safe = table.loc["a rejection class", "flagged (low confidence)"] / table.loc["All", "All"]
        st.markdown(f"{table.loc['All', 'All']:,} petitions with rejection codes the model never saw (fake-name, foi, "
                    f"operational). **{safe:.1%}** are handled safely: a rejection class, flagged for review.")
        st.dataframe(table)
    with tabs[4]:
        st.markdown("Categories of 105 test errors, read one by one (notebook 10).")
        st.dataframe(pd.read_csv(REPORTS / "error_analysis_summary.csv").style.format(precision=3), hide_index=True)
        st.image(str(FIGURES / "error_categories_test.png"), width=800)
    with tabs[5]:
        st.image(str(FIGURES / "architecture.png"), width="stretch")


def about_page(assistant):
    st.title("About")
    st.markdown("""
For each petition the assistant:
1. cleans the title, background and additional details into one text;
2. takes the published petitions that were open at that time as candidates;
3. ranks them by the hybrid score (BM25 + MiniLM cosine) and shows the top 5 as possible duplicates;
4. computes 4 similarity features from the MiniLM cosines;
5. suggests one of 7 outcomes: DistilRoBERTa, temperature scaling, then a logistic regression on the 7 probabilities
   and the 4 similarity features;
6. flags the petition for review when the confidence is below the threshold.

Only the petition text reaches the models. Everything runs on this computer, without external services.
The assistant only suggests: **the moderator makes every decision**.
Data: UK Parliament petitions, Open Government Licence v3.0.
""")
    st.table(pd.DataFrame(assistant.about(), columns=["setting", "value"]).set_index("setting"))


# ---------- the app ----------

st.set_page_config(page_title="Petition Moderation Assistant", layout="wide")
st.session_state.setdefault("decisions", {})          # {file: {row: decision}}, kept while the tab is open
assistant = load_assistant()

with st.sidebar:
    st.header("Petition Moderation Assistant")
    page = st.radio("Page", PAGES, key="page")
    st.divider()
    source = st.radio("Petitions to check", ["Example: 25 test petitions", "Upload a CSV or Excel file"])
    upload = None
    if source.startswith("Upload"):
        upload = st.file_uploader("Columns: action, background; optional: additional_details, id, decision_time",
                                  type=["csv", "xlsx"])
    st.divider()
    st.caption(f"Data up to {assistant.snapshot_time:%d %b %Y}. A suggestion needs review when its confidence is "
               f"below {assistant.threshold:.0%}.")
    st.caption("Suggestions only: the moderator makes every decision. Everything runs on this computer.")

if page in ("Moderation queue", "Petition detail"):
    if source.startswith("Example"):
        data, name = EXAMPLE.read_bytes(), EXAMPLE.name
    elif upload is not None:
        data, name = upload.getvalue(), upload.name
    else:
        st.info("Upload a CSV or Excel file of petitions in the sidebar.")
        st.stop()
    try:
        with st.spinner("Checking the petitions (about 0.1 s each)..."):
            frame, results, candidates = judge(data, name)
    except ValueError as error:
        st.error(f"This file cannot be used: {error}")
        st.stop()
    file_key = hashlib.sha256(data).hexdigest()[:12]
    decisions = st.session_state.decisions.setdefault(file_key, {})
    if page == "Moderation queue":
        queue_page(assistant, results, candidates, name, decisions)
    else:
        detail_page(assistant, frame, results, candidates, decisions, file_key)
elif page == "Try a petition":
    try_page(assistant)
elif page == "Results":
    results_page()
else:
    about_page(assistant)
