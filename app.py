"""Your app.    Run: streamlit run app.py"""
import hmac
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

import api
from model import CLASSES, eval_transform, load_model, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")

st.set_page_config(page_title="Sherlock Bin", page_icon="🕵️", layout="wide")

CSS = """
.stApp {background: linear-gradient(160deg, #14121f, #2b2140, #3b2a1a, #14121f);
        background-size: 400% 400%; animation: bgmove 20s ease infinite; color: #EDE6D6;}
@keyframes bgmove {0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%}}
.block-container {max-width: 1100px; padding-top: 1.5rem;}
h1, h2, h3, h4, h5 {font-family: Georgia, 'Times New Roman', serif; color: #F4D58D !important;}

.hero {text-align:center; padding: 34px 20px 26px; border-radius: 22px; margin-bottom: 18px;
       background: radial-gradient(circle at 50% 0%, rgba(244,213,141,.18), rgba(0,0,0,0) 70%);
       border: 1px solid rgba(244,213,141,.25);}
.hero .icon {font-size: 70px; display:inline-block; animation: sniff 2.4s ease-in-out infinite;}
@keyframes sniff {0%,100%{transform:rotate(-8deg) translateX(-6px)} 50%{transform:rotate(8deg) translateX(6px)}}
.hero .title {font-family: Georgia, serif; font-size: 54px; font-weight: 700; color:#F4D58D;
       letter-spacing: 1px; text-shadow: 0 0 22px rgba(244,213,141,.45);}
.hero .sub {font-style: italic; opacity: .8; font-size: 17px;}
.hero .badges span {display:inline-block; margin: 12px 6px 0; padding: 5px 14px; border-radius: 999px;
       background: rgba(244,213,141,.12); border: 1px solid rgba(244,213,141,.35); font-size: 13px;}

.card {background: rgba(255,255,255,.04); border: 1px solid rgba(244,213,141,.2); border-radius: 18px;
       padding: 18px; height: 100%; transition: transform .25s, box-shadow .25s; animation: rise .7s ease-out both;}
.card:hover {transform: translateY(-6px); box-shadow: 0 12px 30px rgba(244,213,141,.18);}
.card .big {font-size: 34px;} .card .t {font-weight:700; color:#F4D58D; margin-top:6px;}
@keyframes rise {from{transform:translateY(20px);opacity:0} to{transform:translateY(0);opacity:1}}

.verdict {border-radius: 18px; padding: 22px; color: white; position: relative; overflow: hidden;
          animation: pop .55s ease-out, glow 2.2s ease-in-out infinite;}
.verdict .stamp {position:absolute; right:-10px; top:14px; transform: rotate(12deg); border: 3px solid rgba(255,255,255,.85);
          padding: 2px 14px; font-weight: 800; letter-spacing: 3px; border-radius: 6px; opacity: .85;}
@keyframes pop {0%{transform:scale(.6);opacity:0} 80%{transform:scale(1.04)} 100%{transform:scale(1);opacity:1}}
@keyframes glow {0%,100%{box-shadow:0 0 12px rgba(244,213,141,.3)} 50%{box-shadow:0 0 32px rgba(244,213,141,.75)}}

[data-testid="stImage"] img {border-radius: 16px; animation: zoomin .6s ease-out; box-shadow: 0 0 25px rgba(244,213,141,.3);}
@keyframes zoomin {from{transform:scale(.85);opacity:0} to{transform:scale(1);opacity:1}}

.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"] {background: rgba(255,255,255,.05); border-radius: 12px 12px 0 0; padding: 8px 18px;}
.stTabs [aria-selected="true"] {background: rgba(244,213,141,.18) !important; color: #F4D58D !important;}

.stButton > button, .stDownloadButton > button {border-radius: 999px; border: 1px solid #F4D58D;
          background: rgba(244,213,141,.1); color: #F4D58D; transition: all .2s;}
.stButton > button:hover, .stDownloadButton > button:hover {background: #F4D58D; color: #1b1a2e; transform: scale(1.04);}

[data-testid="stFileUploaderDropzone"] {border: 2px dashed rgba(244,213,141,.5); border-radius: 16px; background: rgba(244,213,141,.05);}
[data-testid="stMetric"] {background: rgba(255,255,255,.05); border-radius: 14px; padding: 10px 14px;
          border: 1px solid rgba(244,213,141,.2);}
[data-testid="stSidebar"] {background: rgba(20,18,35,.95); border-right: 1px solid rgba(244,213,141,.25);}
.footer {text-align:center; opacity:.6; font-size: 13px; margin-top: 30px;}
"""
st.markdown("<" + "style>" + CSS + "</" + "style>", unsafe_allow_html=True)

BINS = {  # colour, bin, tip
    "cardboard": ("#B8894F", "🟨 Yellow bin", "Flatten the box to save space."),
    "glass":     ("#2E8B57", "🟩 Glass container", "No caps or lids, please!"),
    "metal":     ("#6F8494", "🟨 Yellow bin", "Cans can be recycled forever."),
    "paper":     ("#3D7CC9", "🟦 Paper bin", "No need to remove the staples."),
    "plastic":   ("#D9862B", "🟨 Yellow bin", "Empty the bottle before throwing it away."),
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


def gradcam(model, image):
    """Sherlock's magnifying glass: highlights the zones the model used to decide."""
    base = image.resize((224, 224))
    x = eval_transform(base).unsqueeze(0).requires_grad_(True)
    layer = model.layer4 if hasattr(model, "layer4") else model.features[-1]
    store = {}

    def hook(module, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.update(grad=g))

    handle = layer.register_forward_hook(hook)
    with torch.enable_grad():
        out = model(x)
        out[0, out.argmax()].backward()
    handle.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["act"]).sum(dim=1)).squeeze().detach()
    cam = (cam / (cam.max() + 1e-8)).numpy()
    cam = Image.fromarray(np.uint8(cam * 255)).resize(base.size, Image.BILINEAR)
    heat = Image.merge("RGB", (cam, cam.point(lambda v: int(v * 0.75)), Image.new("L", cam.size, 0)))
    return Image.blend(base, heat, 0.5)


def hero():
    st.markdown("""
<div class="hero">
  <div class="icon">🕵️</div>
  <div class="title">Sherlock Bin</div>
  <div class="sub">"When you have eliminated the impossible, whatever remains must be recycled."</div>
  <div class="badges"><span>🧠 EfficientNet-B0</span><span>🎯 77% validation</span>
  <span>🔎 Grad-CAM explainability</span><span>🎮 Human vs AI game</span><span>♻️ 5 materials</span></div>
</div>""", unsafe_allow_html=True)


def how_it_works():
    cols = st.columns(4)
    steps = [("📸", "1. Show the evidence", "Upload a photo, use your camera, or pick a random case."),
             ("🧠", "2. Sherlock thinks", "A fine-tuned EfficientNet looks at 4 views of your photo."),
             ("🔎", "3. The magnifying glass", "Grad-CAM reveals where the network looked."),
             ("♻️", "4. The right bin", "Get the verdict, the bin and a recycling tip.")]
    for col, (icon, title, text) in zip(cols, steps):
        col.markdown(f"<div class='card'><div class='big'>{icon}</div><div class='t'>{title}</div>"
                     f"<div style='opacity:.8;font-size:14px'>{text}</div></div>", unsafe_allow_html=True)
    st.write("")


def get_evidence():
    """Return (image, key) from an upload, the camera or a random test photo."""
    source = st.radio("Evidence", ["📁 Upload", "📷 Camera", "🎲 Random case"], horizontal=True,
                      label_visibility="collapsed")
    if source.startswith("📁"):
        file = st.file_uploader("Drop a photo of waste here", type=["jpg", "jpeg", "png"])
    elif source.startswith("📷"):
        file = st.camera_input("Take a photo")
    else:
        files = sorted(TEST_FOLDER.glob("*.jpg"))
        if st.button("🎲 Open a new mystery case") or "random_case" not in st.session_state:
            st.session_state.random_case = random.choice(files)
        path = st.session_state.random_case
        return Image.open(path).convert("RGB"), f"test-{path.stem}"
    if file is None:
        return None, None
    return ImageOps.exif_transpose(Image.open(file)).convert("RGB"), f"{file.name}-{file.size}"


def try_page(model):
    how_it_works()
    image, key = get_evidence()
    if image is None:
        st.info("🕵️ Sherlock is waiting for evidence…")
        return
    with st.spinner("🔎 Sherlock is examining the clues..."):
        probabilities = predict(model, [image])[0].tolist()
    best = max(range(len(CLASSES)), key=lambda i: probabilities[i])
    label, conf = CLASSES[best], probabilities[best]
    color, bin_name, tip = BINS[label]

    seen = st.session_state.setdefault("seen", set())
    history = st.session_state.setdefault("history", [])
    if key not in seen:
        seen.add(key)
        history.insert(0, (image.resize((120, 120)), label, conf))

    left, right = st.columns([1, 1], gap="large")
    left.image(image, use_container_width=True, caption=f"📁 Case #{len(history)}")
    with right:
        if conf < CONFIDENCE_MIN:
            second = sorted(range(len(CLASSES)), key=lambda i: -probabilities[i])[1]
            st.warning(f"🤔 Elementary… or not! I hesitate between **{label}** and **{CLASSES[second]}**. "
                       "Try a closer photo with more light.")
        else:
            st.markdown(
                f"<div class='verdict' style='background:linear-gradient(135deg,{color},#1b1a2e)'>"
                f"<div class='stamp'>SOLVED</div>"
                f"<div style='font-size:14px;opacity:.85'>Sherlock's verdict</div>"
                f"<div style='font-size:40px;font-weight:800;font-family:Georgia,serif'>{label.capitalize()}</div>"
                f"<div style='font-size:20px'>{bin_name}</div></div>", unsafe_allow_html=True)
            st.write("")
            st.progress(conf, f"Confidence: {conf:.0%}")
            st.info(f"♻️ {tip}")
            st.markdown(f"> 🕵️ *{QUOTES[label]}*")
            if conf > 0.9:
                st.balloons()

    st.markdown("### 🔎 Sherlock's magnifying glass")
    st.caption("Grad-CAM: the bright zones are where the network looked to make its decision.")
    g1, g2, g3 = st.columns([1, 1, 1.3], gap="large")
    g1.image(image.resize((224, 224)), caption="The evidence")
    g2.image(gradcam(model, image), caption="Where Sherlock looked")
    with g3:
        st.markdown("##### 📊 The clues")
        st.bar_chart(pd.Series(probabilities, index=CLASSES), horizontal=True, color="#F4D58D")

    if len(history) > 1:
        st.markdown("### 🗂️ Today's case files")
        cols = st.columns(6)
        for col, (thumb, lab, c) in zip(cols, history[:6]):
            col.image(thumb, caption=f"{lab} · {c:.0%}")


def game_page(model):
    st.header("🎮 Beat Sherlock")
    st.caption("Guess the material before the detective does. Can a human beat the AI?")
    score = st.session_state.setdefault("game", {"you": 0, "sherlock": 0, "rounds": 0})
    new_round = st.button("🔄 New round")
    if new_round or "round" not in st.session_state:
        truth = random.choice(CLASSES)
        path = random.choice(sorted(Path("data/train", truth).glob("*")))
        st.session_state.round = (str(path), truth)
        st.session_state.answered = False
    path, truth = st.session_state.round
    img = Image.open(path).convert("RGB")
    a, b = st.columns([1, 1], gap="large")
    a.image(img, use_container_width=True)
    with b:
        guess = st.radio("Your guess", CLASSES, format_func=str.capitalize, key=f"guess-{path}")
        if st.button("🔍 Reveal the truth", disabled=st.session_state.answered):
            sher = CLASSES[int(predict(model, [img])[0].argmax())]
            score["rounds"] += 1
            score["you"] += int(guess == truth)
            score["sherlock"] += int(sher == truth)
            st.session_state.answered = True
            st.session_state.reveal = (guess, sher)
        if st.session_state.answered:
            g, s = st.session_state.reveal
            st.markdown(f"### It was **{truth}**!")
            st.markdown(f"👤 You: **{g}** {'✅' if g == truth else '❌'}  \n🕵️ Sherlock: **{s}** {'✅' if s == truth else '❌'}")
            if g == truth and s != truth:
                st.balloons()
                st.success("Incredible! You out-smarted Sherlock!")
    c1, c2, c3 = st.columns(3)
    c1.metric("👤 You", score["you"])
    c2.metric("🕵️ Sherlock", score["sherlock"])
    c3.metric("Rounds", score["rounds"])


@st.cache_data(show_spinner="Sherlock reviews his old cases...")
def validation_report(version):
    from train import make_loaders
    _, val_loader = make_loaders()
    model = get_model(version)
    ys, ps = [], []
    with torch.no_grad():
        for x, y in val_loader:
            ps += model(x).argmax(dim=1).tolist()
            ys += y.tolist()
    return ys, ps


def lab_page(version):
    st.header("🧪 Sherlock's lab")
    st.caption("How good is the detective? Measured on 100 validation photos he never trained on.")
    ys, ps = validation_report(version)
    acc = float(np.mean(np.array(ys) == np.array(ps)))
    per = {c: float(np.mean([p == y for y, p in zip(ys, ps) if y == i])) for i, c in enumerate(CLASSES)}
    worst = min(per, key=per.get)
    best = max(per, key=per.get)
    c1, c2, c3 = st.columns(3)
    c1.metric("🎯 Validation accuracy", f"{acc:.0%}")
    c2.metric("🏆 Easiest material", best.capitalize(), f"{per[best]:.0%}")
    c3.metric("😰 Hardest material", worst.capitalize(), f"{per[worst]:.0%}", delta_color="inverse")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### Accuracy per material")
        st.bar_chart(pd.Series(per), color="#F4D58D")
    with right:
        st.markdown("##### Confusion matrix (rows = truth, columns = Sherlock)")
        cm = pd.crosstab(pd.Series([CLASSES[y] for y in ys], name="truth"),
                         pd.Series([CLASSES[p] for p in ps], name="Sherlock"))
        st.dataframe(cm.reindex(index=CLASSES, columns=CLASSES, fill_value=0), use_container_width=True)
    mistakes = [f"{CLASSES[y]} → {CLASSES[p]}" for y, p in zip(ys, ps) if y != p]
    if mistakes:
        top = pd.Series(mistakes).value_counts()
        st.info(f"🕵️ Sherlock's weakness: he most often confuses **{top.index[0]}** ({top.iloc[0]} times).")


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
            "TrivialAugmentWide + RandomErasing + 4-view TTA at prediction"],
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
- **Test-time augmentation**: each photo is seen 4 times (normal, mirrored, zoomed, zoomed + mirrored) and the predictions are averaged.
- **Explainability with Grad-CAM**: Sherlock's magnifying glass shows which zones of the photo the network used.
- **The lab**: per-class accuracy and a confusion matrix to understand Sherlock's mistakes.
- **Beat Sherlock**: a mini-game where humans compete against the AI.
- **Sherlock knows when to doubt**: below 55% confidence, the app admits it is unsure.
- **Random case**: visitors can test the model on an unseen test photo in one click.
- **A useful and fun app**: the right bin, a recycling tip, a Sherlock quote and today's case files.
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
hero()
model, version = None, None
if MODEL_FILE.exists():
    version = MODEL_FILE.stat().st_mtime
    model = get_model(version)
else:
    st.info("No model yet. Complete the TO_DOs, then run: python train.py")

try_tab, game_tab, lab_tab, about_tab, submit_tab = st.tabs(
    ["🔍 Investigate", "🎮 Beat Sherlock", "🧪 The lab", "📜 The case notes", "📮 Submit"])
with try_tab:
    if model is not None:
        try_page(model)
with game_tab:
    if model is not None:
        game_page(model)
with lab_tab:
    if model is not None:
        lab_page(version)
with about_tab:
    about_page()
with submit_tab:
    submit_page(model, version)

with st.sidebar:
    st.markdown("## 🗂️ Case file")
    history = st.session_state.get("history", [])
    st.metric("Cases solved", len(history))
    if history:
        counts = pd.Series([h[1] for h in history]).value_counts()
        st.metric("Most common suspect", counts.index[0].capitalize())
        st.metric("Average confidence", f"{np.mean([h[2] for h in history]):.0%}")
    game = st.session_state.get("game")
    if game and game["rounds"]:
        st.metric("Human vs Sherlock", f"{game['you']} – {game['sherlock']}")
    st.metric("Detective", "EfficientNet-B0")
    st.metric("Validation accuracy", "77%")
    st.caption("Built by Ranim Mhiri · PSL Dauphine Tunis")

st.markdown("<div class='footer'>🕵️ Sherlock Bin · Deep Learning for Image Analysis · PSL Dauphine Tunis</div>",
            unsafe_allow_html=True)