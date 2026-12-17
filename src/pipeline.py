"""Moderation assistant: petitions in, an Excel moderation queue out.

For each petition it repeats the steps of the notebooks, with the same code and the frozen settings:
  1. clean the three text fields into one text (02);
  2. take the published petitions that are open at time t as candidates (04, locked rule 5);
  3. rank the candidates with the hybrid score, BM25 + MiniLM cosine, and keep the top 5 (07);
  4. compute the 4 similarity features from the MiniLM cosines (08);
  5. DistilRoBERTa logits -> temperature -> fusion model -> 7 probabilities (08, 09);
  6. flag the petition for review if its top probability is below the frozen threshold.
Nothing is trained here: every setting comes from reports/frozen_config.json and every model is a saved one.
The queue only suggests; the moderator makes every decision.

Run from the repository folder:
  .venv\\Scripts\\python.exe src\\pipeline.py --input petitions.csv --output queue.xlsx
The input is a CSV or Excel file with the columns action and background. additional_details, id and
decision_time are optional. Any other column is ignored: only the cleaned text reaches the models.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

from fusion import SIMILARITY_COLUMNS, apply_temperature, similarity_features
from preprocess import CLASSES, MODEL_INPUTS, build_text, clean_text, leakage_check
from retrieval import BM25Index, hybrid_scores
from splits import CandidatePools

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"
P_COLUMNS = [f"p_{c}" for c in CLASSES]
MAX_LENGTH = 256          # DistilRoBERTa input length, as in fine-tuning (locked)
TOP_K = 5                 # candidates shown to the moderator
SITE = "https://petition.parliament.uk/petitions/"

# One plain sentence per predicted class. These describe the suggestion; they are not the official wording.
REASONS = {
    "published": "No rejection reason found: it asks the UK Government or Parliament for an action.",
    "duplicate": "Very similar to open petition #{id} (similarity {similarity:.2f}).",
    "irrelevant": "May be about something the UK Government or Parliament is not directly responsible for.",
    "no-action": "May not ask the UK Government or Parliament for a clear action.",
    "honours": "May be about honours or appointments.",
    "already-happening": "The UK Government or Parliament may already be doing what it asks for.",
    "local": "May be a local matter for a council or another local body.",
}


def load_minilm_vectors(wanted_ids):
    """Cached MiniLM vectors (computed on Colab) of these petitions, in this order."""
    ids = np.load(DATA / "embeddings" / "minilm_ids.npy")
    vectors = np.load(DATA / "embeddings" / "minilm_vectors.npy", mmap_mode="r")   # read only the rows needed
    row = pd.Series(np.arange(len(ids)), index=ids)
    return np.asarray(vectors[row.loc[wanted_ids].to_numpy()])


def prepare_input(frame, as_of):
    """Clean the text fields and fill in the optional columns. Returns only what the pipeline uses."""
    frame = frame.reset_index(drop=True)
    missing = sorted({"action", "background"} - set(frame.columns))
    if missing:
        raise ValueError(f"the input needs the columns action and background; missing: {missing}")
    details = frame["additional_details"] if "additional_details" in frame else pd.Series([None] * len(frame))

    out = pd.DataFrame({"input_row": np.arange(1, len(frame) + 1)})
    out["id"] = pd.to_numeric(frame["id"], errors="coerce").astype("Int64") if "id" in frame else pd.NA
    out["action"] = frame["action"].map(clean_text)
    out["text"] = [build_text(a, b, d) for a, b, d in zip(frame["action"], frame["background"], details)]
    # The pool time: the row's own decision time if given (e.g. a test petition), else as_of.
    out["decision_time"] = pd.to_datetime(frame["decision_time"], utc=True).fillna(as_of) if "decision_time" in frame else as_of
    empty = out["text"] == ""
    if empty.any():
        raise ValueError(f"these input rows have no text: {out.loc[empty, 'input_row'].tolist()}")
    return out


def reason(label, best_candidate):
    """The sentence for the Queue sheet; a duplicate names its best match."""
    if label != "duplicate":
        return REASONS[label]
    if best_candidate is None:
        return "Looks like a duplicate, but no open petition was found to compare with."
    return REASONS["duplicate"].format(id=best_candidate["candidate_id"], similarity=best_candidate["similarity"])


class Assistant:
    """Loads the frozen settings, the candidate petitions and the saved models once, then judges petitions."""

    def __init__(self, live_models=True):
        self.config = json.load(open(REPORTS / "frozen_config.json"))
        assert self.config["classes"] == CLASSES
        retrieval, classification = self.config["retrieval"], self.config["classification"]
        self.k1, self.b, self.alpha = retrieval["bm25_k1"], retrieval["bm25_b"], retrieval["alpha"]
        self.pool_clip = classification["pool_size_clip"]
        self.threshold = self.config["review"]["threshold"]

        # Candidates = the published petitions, kept in CandidatePools.ids order (the order of every pool mask).
        petitions = pd.read_parquet(DATA / "petitions.parquet",
                                    columns=["id", "label", "action", "text", "opened_at", "closed_at", "decision_time"])
        self.snapshot_time = petitions["decision_time"].max()      # the last moment the data covers
        self.pools = CandidatePools(petitions)
        published = petitions.set_index("id").loc[self.pools.ids]
        self.titles = published["action"].to_numpy()
        self.index = BM25Index(published["text"].tolist())
        self.pool_vectors = load_minilm_vectors(self.pools.ids)     # cached = live encoding (cosine 0.999999)
        del petitions, published

        saved = joblib.load(MODELS / "fusion" / "fusion.joblib")
        assert round(saved["temperature"], 4) == classification["temperature"]
        self.temperature = saved["temperature"]
        self.fusion = saved["fusion"][classification["final_model"]]    # "distilroberta+similarity"

        self.encoder = self.tokenizer = self.classifier = None
        if live_models:
            self.load_live_models()

    def load_live_models(self):
        """MiniLM (sentence vectors) and the fine-tuned DistilRoBERTa, both on the CPU."""
        # Imported here, so the pipeline check with cached vectors and logits runs without torch.
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.encoder = SentenceTransformer(str(MODELS / "minilm"), device="cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(MODELS / "distilroberta")
        self.classifier = AutoModelForSequenceClassification.from_pretrained(MODELS / "distilroberta").eval()
        assert [self.classifier.config.id2label[i] for i in range(len(CLASSES))] == CLASSES

    def encode(self, texts):
        """Unit-length MiniLM vectors, so a dot product is the cosine similarity."""
        return self.encoder.encode(list(texts), batch_size=32, normalize_embeddings=True, convert_to_numpy=True)

    def logits(self, texts, batch_size=16):
        """DistilRoBERTa logits, one row per text, columns in CLASSES order."""
        import torch
        texts = list(texts)
        order = np.argsort([len(t) for t in texts])      # similar lengths in a batch = less padding = faster
        out = np.zeros((len(texts), len(CLASSES)), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                rows = order[start:start + batch_size]
                batch = self.tokenizer([texts[i] for i in rows], truncation=True, max_length=MAX_LENGTH,
                                       padding=True, return_tensors="pt")
                out[rows] = self.classifier(**batch).logits.float().numpy()
        return out

    def search(self, text, vector, t, query_id=None):
        """The 4 similarity features and the top-5 candidates of one petition judged at time t."""
        mask = self.pools.mask(t, query_id)                  # open published petitions at t, never the petition itself
        members = self.pool_vectors[mask]
        features = similarity_features(vector, members)       # [top-1, mean of top 5, top-1 minus top-2, pool size]
        cosine = members @ vector
        hybrid = hybrid_scores(self.index.scores(text, mask, self.k1, self.b), cosine, self.alpha)
        top = np.argsort(-hybrid, kind="stable")[:TOP_K]
        ids, titles = self.pools.ids[mask], self.titles[mask]
        candidates = [{"rank": rank + 1, "candidate_id": int(ids[i]), "candidate_title": titles[i],
                       "similarity": float(cosine[i]), "hybrid_score": float(hybrid[i])}
                      for rank, i in enumerate(top)]
        return features, candidates

    def probabilities(self, logits, features):
        """Final probabilities: temperature-scaled DistilRoBERTa probabilities + 4 similarity features -> fusion model."""
        X = pd.DataFrame(apply_temperature(logits, self.temperature), columns=P_COLUMNS)
        X[SIMILARITY_COLUMNS] = features
        X["pool_size"] = X["pool_size"].clip(*self.pool_clip)     # frozen decision of 08
        leakage_check(X, allowed=P_COLUMNS + SIMILARITY_COLUMNS)
        return self.fusion.predict_proba(X.to_numpy())

    def run(self, frame, as_of=None, vectors=None, logits=None):
        """Judge every petition in frame. Returns (results, candidates), one row per petition / per candidate.

        vectors and logits: None computes them with the live models; the check notebook passes the cached ones.
        """
        as_of = self.snapshot_time if as_of is None else pd.to_datetime(as_of, utc=True)
        frame = prepare_input(frame, as_of)
        late = int((frame["decision_time"] > self.snapshot_time).sum())
        if late:
            print(f"note: {late} petitions are judged after the end of the data ({self.snapshot_time:%d %b %Y %H:%M} UTC); "
                  "petitions opened or closed since then are unknown, so their pool is the one at that time")

        leakage_check(frame[MODEL_INPUTS])                    # only the text reaches the models
        texts = frame["text"].tolist()
        vectors = self.encode(texts) if vectors is None else vectors
        logits = self.logits(texts) if logits is None else logits

        features, candidates = [], []
        for i, row in enumerate(frame.itertuples(index=False)):
            query_id = None if pd.isna(row.id) else int(row.id)
            f, found = self.search(row.text, vectors[i], row.decision_time, query_id)
            features.append(f)
            candidates.append(found)
        features = np.array(features, dtype=float)
        probabilities = self.probabilities(logits, features)

        rows = np.arange(len(frame))
        best = probabilities.argmax(axis=1)
        others = probabilities.copy()
        others[rows, best] = -1
        second = others.argmax(axis=1)
        predicted = np.array(CLASSES)[best]
        results = pd.DataFrame({
            "input_row": frame["input_row"], "id": frame["id"], "title": frame["action"],
            "predicted": predicted, "confidence": probabilities[rows, best],
            "needs_review": probabilities[rows, best] < self.threshold,
            "second_choice": np.array(CLASSES)[second], "second_probability": probabilities[rows, second],
            "reason": [reason(p, c[0] if c else None) for p, c in zip(predicted, candidates)],
            "decision_time": frame["decision_time"], "text": frame["text"]})
        results[P_COLUMNS] = probabilities
        results[SIMILARITY_COLUMNS] = features                   # pool_size here is the real size, before clipping
        found = pd.DataFrame([{"input_row": r, "id": i, **c} for r, i, cs in zip(frame["input_row"], frame["id"], candidates)
                              for c in cs],
                             columns=["input_row", "id", "rank", "candidate_id", "candidate_title", "similarity",
                                      "hybrid_score"])           # fixed columns, also when no pool has a member
        return results, found

    def about(self):
        """Settings for the About sheet of the queue."""
        return [
            ("What this is", "Suggestions from the petition moderation assistant. The moderator makes every decision."),
            ("Data covers up to", f"{self.snapshot_time:%d %b %Y %H:%M} UTC"),
            ("Candidates", "published petitions open at the petition's time (opened by t + 48 h, not closed before t)"),
            ("Duplicate ranking", f"hybrid: {self.alpha} x BM25 (k1 {self.k1}, b {self.b}) + {1 - self.alpha:.1f} x "
                                  f"cosine of {self.config['retrieval']['embedding_model']} vectors"),
            ("similarity", "cosine of the MiniLM vectors, 0 to 1; higher = closer in meaning. The order of the 5 duplicates "
                           "comes from the hybrid score, which also counts shared words, so it can differ slightly"),
            ("Classifier", "fine-tuned DistilRoBERTa -> temperature "
                           f"{self.temperature:.3f} -> logistic regression on 7 probabilities + 4 similarity features"),
            ("confidence", "the probability of the predicted class"),
            ("needs review", f"yes if confidence < {self.threshold}"),
            ("Pool size feature", f"clipped to {self.pool_clip[0]}-{self.pool_clip[1]} (the validation range)"),
        ]


def write_queue(results, candidates, path, about, decisions=None):
    """Excel moderation queue with the sheets Queue (least confident first), Candidates and About.

    decisions: optional {input_row: text} from the app; it adds a "moderator decision" column at the end.
    """
    links = {r: g.sort_values("rank") for r, g in candidates.groupby("input_row")} if len(candidates) else {}
    queue = results.sort_values("confidence", kind="stable").reset_index(drop=True)
    sheet = pd.DataFrame({
        "row": queue["input_row"], "id": queue["id"], "title": queue["title"], "suggestion": queue["predicted"],
        "confidence": queue["confidence"], "needs review": np.where(queue["needs_review"], "yes", ""),
        "second choice": [f"{c} ({p:.0%})" for c, p in zip(queue["second_choice"], queue["second_probability"])],
        "reason": queue["reason"]})
    for k in range(1, TOP_K + 1):
        sheet[f"duplicate {k}"] = [
            f"#{links[r].iloc[k - 1]['candidate_id']} ({links[r].iloc[k - 1]['similarity']:.2f})"
            if r in links and len(links[r]) >= k else "" for r in queue["input_row"]]
    sheet["open petitions searched"] = queue["pool_size"].astype(int)
    sheet["petition text"] = queue["text"]
    if decisions is not None:
        sheet["moderator decision"] = [decisions.get(r, "") for r in queue["input_row"]]

    found = candidates.rename(columns={"input_row": "row", "candidate_id": "candidate id", "candidate_title": "candidate title"})
    found = found[["row", "id", "rank", "candidate id", "candidate title", "similarity"]] if len(found) else found
    if len(found):
        found["link"] = SITE + found["candidate id"].astype(str)
    info = pd.DataFrame(about, columns=["item", "value"])

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        sheet.to_excel(writer, sheet_name="Queue", index=False)
        found.to_excel(writer, sheet_name="Candidates", index=False)
        info.to_excel(writer, sheet_name="About", index=False)
        book = writer.book
        style_sheet(book["Queue"], {"A": 6, "B": 9, "C": 45, "D": 17, "E": 11, "F": 8, "G": 22, "H": 50,
                                    "I": 14, "J": 14, "K": 14, "L": 14, "M": 14, "N": 11, "O": 90, "P": 40})
        style_sheet(book["Candidates"], {"A": 6, "B": 9, "C": 6, "D": 12, "E": 70, "F": 10, "G": 48})
        style_sheet(book["About"], {"A": 20, "B": 110})

        q = book["Queue"]
        review_fill = PatternFill("solid", fgColor="FCE4D6")      # light orange = needs review
        link_font = Font(color="0563C1", underline="single")
        for i, r in enumerate(queue["input_row"], start=2):
            q.cell(i, 5).number_format = "0%"
            for col in (3, 8):                                 # title and reason wrap; the long text stays on one line
                q.cell(i, col).alignment = Alignment(wrap_text=True, vertical="top")
            if queue.loc[i - 2, "needs_review"]:
                for col in range(1, 9):
                    q.cell(i, col).fill = review_fill
            for k in range(1, TOP_K + 1):
                if r in links and len(links[r]) >= k:
                    cell = q.cell(i, 8 + k)
                    cell.hyperlink, cell.font = SITE + str(links[r].iloc[k - 1]["candidate_id"]), link_font
        c = book["Candidates"]
        for i in range(2, len(found) + 2):
            c.cell(i, 6).number_format = "0.00"
            c.cell(i, 7).hyperlink, c.cell(i, 7).font = c.cell(i, 7).value, link_font
        for row in book["About"].iter_rows(min_row=2):
            row[1].alignment = Alignment(wrap_text=True, vertical="top")


def style_sheet(ws, widths):
    """Bold header row, frozen under the header, a filter on every column, and the column widths."""
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for column, width in widths.items():
        ws.column_dimensions[column].width = width


def read_input(path):
    """A CSV (UTF-8) or Excel file of petitions."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError("the input must be a .csv or .xlsx file")


def main():
    parser = argparse.ArgumentParser(description="Petition moderation assistant: petitions in, Excel moderation queue out.")
    parser.add_argument("--input", required=True,
                        help="CSV or Excel file with the columns action and background (optional: additional_details, id, decision_time)")
    parser.add_argument("--output", required=True, help="the Excel file to write, e.g. queue.xlsx")
    parser.add_argument("--as-of", help="UTC time of the candidate pool for rows without a decision_time "
                                        "(default: the end of the data, 25 Sep 2026)")
    args = parser.parse_args()

    frame = read_input(args.input)
    start = time.time()
    assistant = Assistant()
    print(f"models and {len(assistant.pools.ids):,} candidate petitions loaded in {time.time() - start:.0f} s")
    start = time.time()
    results, candidates = assistant.run(frame, as_of=args.as_of)
    seconds = time.time() - start
    write_queue(results, candidates, args.output, assistant.about())
    print(f"{len(results):,} petitions in {seconds:.0f} s ({seconds / len(results):.2f} s each); "
          f"{int(results['needs_review'].sum()):,} need review")
    print(results["predicted"].value_counts().reindex(CLASSES, fill_value=0).to_string())
    print(f"queue written to {args.output}")


if __name__ == "__main__":
    main()
