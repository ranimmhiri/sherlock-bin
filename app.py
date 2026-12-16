"""Your app.    Run: streamlit run app.py"""
import hmac
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import api
from model import CLASSES, load_model, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")

st.set_page_config(page_title="Sherlock Bin", page_icon="🕵️", layout="centered")

CSS = """
.stApp {background: linear-gradient(160deg, #1b1a2e, #2b2140, #3b2a1a, #1b1a2e);
        background-size: 400% 400%; animation: bgmove 18s ease infinite;}
@keyframes bgmove {0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%}}
h1 {animation: float 3s ease-in-out infinite;}
@keyframes float {0%,100%{transform:translateY(0)} 50%{transform:translateY(-6px)}}
h1, h2, h3 {font-family: Georgia, serif; color: #F4D58D !important;}
.stTabs [aria-selected="true"] {color: #F4D58D !important;}
[data-testid="stImage"] img {border-radius: 14px; animation: zoomin .6s ease-out;
        box-shadow: 0 0 25px rgba(244,213,141,.35);}
@keyframes zoomin {from{transform:scale(.85);opacity:0} to{transform:scale(1);opacity:1}}
[data-testid="stMarkdownContainer"] div[style*="border-radius:14px"] {animation: pop .5s ease-out, glow 2s ease-in-out infinite;}
@keyframes pop {0%{transform:scale(.6);opacity:0} 80%{transform:scale(1.05)} 100%{transform:scale(1);opacity:1}}
@keyframes glow {0%,100%{box-shadow:0 0 10px rgba(244,213,141,.3)} 50%{box-shadow:0 0 28px rgba(244,213,141,.7)}}
"""
st.markdown("<" + "style>" + CSS + "</" + "style>", unsafe_allow_html=True)

BINS = {  # colour, bin, tip
    "cardboard": ("#C8A165", "🟨 Yellow bin", "Flatten the box to save space."),
    "glass":     ("#2E8B57", "🟩 Glass container", "No caps or lids, please!"),
    "metal":     ("#8A9BA8", "🟨 Yellow bin", "Cans can be recycled forever."),
    "paper":     ("#4A90D9", "🟦 Paper bin", "No need to remove the staples."),
    "plastic":   ("#E8A33D", "🟨 Yellow bin", "Empty the bottle before throwing it away."),
}
QUOTES = {
    "cardboard": "A box, Watson! The corrugated layers gave it away.",
    "glass": "Transparent as a guilty conscience. Glass, without a doubt.",
    "metal": "That metallic shine never lies. Case closed.",
    "paper": "Thin, light, and full of stories. Paper, my dear Watson.",
    "plastic": "Plastic! The usual suspect of every ocean crime.",
}
CONFIDENCE_MIN = 0.55  # below this, Sherlock admits he is not sure


@st.cache_resource(show_spinner="Loading the model")
def get_model(changed_at):          # reloaded only when model.pt changes
    return load_model(MODEL_FILE)


def try_page(model):
    st.markdown("### 🔍 Show Sherlock a piece of waste")
    st.caption("He inspects the material and tells you which bin it belongs in.")
    source = st.radio("Photo", ["📁 Upload", "📷 Camera"], horizontal=True, label_visibility="collapsed")
    file = (st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
            if source.startswith("📁") else st.camera_input("Take a photo"))
    if file is None:
        return
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    with st.spinner("🔎 Sherlock is examining the clues..."):
            probabilities = predict(model, [image])[0].tolist()
    best = max(range(len(CLASSES)), key=lambda i: probabilities[i])
    label, conf = CLASSES[best], probabilities[best]
    color, bin_name, tip = BINS[label]
    st.session_state.cases = st.session_state.get("cases", 0) + 1
    st.caption(f"📁 Case #{st.session_state.cases} solved today")

    left, right = st.columns([1, 1])
    left.image(image, use_container_width=True)
    with right:
        if conf < CONFIDENCE_MIN:
            second = sorted(range(len(CLASSES)), key=lambda i: -probabilities[i])[1]
            st.warning(f"🤔 Elementary… or not! I hesitate between **{label}** and **{CLASSES[second]}**. "
                       "Try a closer photo with more light.")
        else:
            st.markdown(
                f"<div style='background:{color};padding:18px;border-radius:14px;color:white'>"
                f"<div style='font-size:14px;opacity:.9'>Sherlock's verdict</div>"
                f"<div style='font-size:32px;font-weight:700'>{label.capitalize()}</div>"
                f"<div style='font-size:18px'>{bin_name}</div></div>", unsafe_allow_html=True)
            st.progress(conf, f"Confidence: {conf:.0%}")
            st.info(f"♻️ {tip}")
            st.markdown(f"> 🕵️ *{QUOTES[label]}*")
            if conf > 0.9:
                st.balloons()
    st.markdown("##### The clues")
    st.bar_chart(pd.Series(probabilities, index=CLASSES), horizontal=True)


def about_page():
    st.header("🕵️ The investigation behind Sherlock Bin")
    st.write("By **Ranim Mhiri**, Master's student, PSL Dauphine Tunis.")
    st.subheader("My experiment log")
    st.table(pd.DataFrame({
        "What I changed": [
            "MobileNetV3, last layer only + basic augmentation",
            "Unfroze head + last 3 blocks, 15 epochs, lr 5e-4",
            "EfficientNet-B0 + label smoothing 0.1",
            "Full fine-tuning, 10x smaller lr for old layers, cosine schedule",
            "TrivialAugmentWide + RandomErasing, + flip TTA at prediction"],
        "Validation accuracy": ["63%", "72%", "74%", "76%", "77% (live score 73%)"],
        "What I think": [
            "Good start, but a frozen network cannot adapt to waste",
            "+9 points, but overfitting (train loss 0.13)",
            "Stronger network, label smoothing fights overconfidence",
            "Much more stable: old ImageNet knowledge is preserved",
            "Slower learning but best generalisation"],
    }))
    st.subheader("My ideas")
    st.markdown("""
- **Two learning speeds**: the pre-trained layers learn 10x slower than the new head, so ImageNet knowledge is kept.
- **Strong, automatic augmentation** (TrivialAugment + RandomErasing): the model must recognise the material even when part of the object is hidden.
- **Test-time augmentation**: each photo is also seen mirrored, and both predictions are averaged.
- **Sherlock knows when to doubt**: below 55% confidence, the app admits it is unsure.
- **A useful and fun app**: the right bin, a recycling tip, a Sherlock quote and a case counter.
""")


# ------------------------------------------------------------------ submission page: complete, nothing to change
def predict_test_set(model):
    files = sorted(TEST_FOLDER.glob("*.jpg"))
    names, bar = [], st.progress(0.0, "Looking at the test images")
    for i in range(0, len(files), 32):
        images = [Image.open(f).convert("RGB") for f in files[i:i + 32]]
        names += [CLASSES[k] for k in predict(model, images).argmax(dim=1).tolist()]
        bar.progress(len(names) / len(files), f"{len(names)} of {len(files)} images")
    bar.empty()
    return pd.DataFrame({"id": [f.stem for f in files], "prediction": names})


def show_error(e):
    st.error("\n\n".join([str(e), *[f"- {d}" for d in e.details]]))


def submit_page(model, version):
    st.header("Send our predictions")
    pin = api.get_secret("APP_PIN")
    if not pin:
        st.warning("Choose an APP_PIN in your .env file (or in the Secrets box online): it keeps visitors off this page.")
        return
    if not st.session_state.get("unlocked"):
        with st.form("pin"):
            typed = st.text_input("Team PIN", type="password")
            if st.form_submit_button("Enter"):
                if hmac.compare_digest(typed.encode(), pin.encode()):
                    st.session_state.unlocked = True
                    st.rerun()
                time.sleep(1)
                st.error("Wrong PIN.")
        return

    if st.button("Check our token"):
        try:
            team = api.check_team()
            st.success(f"Hello {team['team']}. Submissions are {'open' if team['phase'] == 'open' else 'closed'}, "
                       f"{team['attempts_left']} attempts left.")
        except api.ApiError as e:
            show_error(e)

    if model is None:
        return
    if st.button("1. Predict the test images"):
        st.session_state.table, st.session_state.table_version = predict_test_set(model), version
    table = st.session_state.get("table")
    if table is None:
        return
    if st.session_state.table_version != version:
        st.warning("Your model has changed: predict the test images again.")
        return
    csv_text = table.to_csv(index=False)
    st.write("Images per class:", table["prediction"].value_counts().reindex(CLASSES, fill_value=0).to_frame("images").T)
    st.download_button("Download the CSV", csv_text, "submission.csv", "text/csv")

    already_sent = st.session_state.get("sent") == csv_text
    if st.button("2. Send to the leaderboard (uses 1 attempt)", type="primary", disabled=already_sent):
        try:
            with st.spinner("Sending"):
                st.session_state.result = api.submit(csv_text)
            st.session_state.sent = csv_text
            st.rerun()
        except api.ApiError as e:
            show_error(e)
    if already_sent:
        r = st.session_state.result
        st.success(r["message"])
        for column, name, value in zip(st.columns(4), ["Score", "Best score", "Rank", "Attempts left"],
                                       [f"{r['score']:.1%}", f"{r['best_score']:.1%}", r["rank"], r["attempts_left"]]):
            column.metric(name, value)


# ------------------------------------------------------------------ the app
st.title("🕵️ Sherlock Bin")
st.caption("*\"When you have eliminated the impossible, whatever remains must be recycled.\"*")
model, version = None, None
if MODEL_FILE.exists():
    version = MODEL_FILE.stat().st_mtime
    model = get_model(version)
else:
    st.info("No model yet. Complete the TO_DOs, then run: python train.py")

try_tab, about_tab, submit_tab = st.tabs(["🔍 Try it", "📜 About", "📮 Submit"])
with try_tab:
    if model is not None:
        try_page(model)
with about_tab:
    about_page()
with submit_tab:
    submit_page(model, version)