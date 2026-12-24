
# """
# Motor Bearing Fault Diagnosis - Gradio application
# ==================================================
# Built to match the training notebook (bearing_fault_diagnosis.ipynb):

#   .mat file -> Drive-End signal -> (48 kHz -> 12 kHz resample) -> 2,048-sample windows
#   -> STFT (nperseg 128, overlap 64) -> log1p(|Z|) -> min-max with TRAINING limits
#   -> Custom CNN (64x64)  or  ResNet18 (65x33, resized inside the model)
#   -> majority vote over windows -> Grad-CAM explanation

# Run:
#     python app.py
# Then open http://127.0.0.1:7860

# Folder layout expected:
#     app.py
#     models/
#         final_custom_cnn.keras      (or best_custom_cnn.keras)
#         final_resnet18.keras        (or best_resnet18.keras)
# """
# import inspect
# import os

# os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # quieter TensorFlow logs

# from pathlib import Path

# import gradio as gr
# import keras
# import matplotlib

# matplotlib.use("Agg")
# import numpy as np
# import tensorflow as tf
# from matplotlib.figure import Figure
# from scipy.io import loadmat
# from scipy.signal import resample_poly, stft

# try:
#     import keras_hub  # noqa: F401  (registers the ResNet layers needed to load the model)
# except ImportError:
#     keras_hub = None

# # ----------------------------------------------------------------------------
# # Settings copied from the notebook - do not change them, or the models
# # will see different inputs than the ones they were trained on.
# # ----------------------------------------------------------------------------
# CLASS_NAMES = ["Ball Fault", "Inner Race Fault", "Normal", "Outer Race Fault"]  # label order
# TARGET_FS = 12_000          # all signals are converted to 12 kHz
# WINDOW_SIZE = 2048          # samples per window, no overlap
# NPERSEG = 128               # STFT segment length
# NOVERLAP = 64               # STFT overlap
# TRAIN_MIN = 8.8215557e-13   # min of the log1p spectrograms in the TRAINING set
# TRAIN_MAX = 1.3636278       # max of the log1p spectrograms in the TRAINING set
# CNN_IMAGE_SIZE = 64         # Custom CNN input: 64 x 64 x 1
# MAX_WINDOWS = 60            # at most 60 windows per file (keeps the app fast)

# CNN_LAST_CONV = "conv2d_2"                 # Grad-CAM layer of the Custom CNN
# RESNET_LAST_CONV = "stack3_block1_2_conv"  # Grad-CAM layer of ResNet18 (7 x 7 x 512)

# MODEL_FILES = {
#     "Custom CNN": ["final_custom_cnn.keras", "best_custom_cnn.keras"],
#     "ResNet18 (Transfer Learning)": ["final_resnet18.keras", "best_resnet18.keras"],
# }

# # Results measured in the notebook (shown in the "Model results" tab)
# NOTEBOOK_RESULTS = {
#     "Custom CNN": {"window": "96.84 %", "recording": "94.12 %", "f1": "95.56 %"},
#     "ResNet18 (Transfer Learning)": {"window": "88.83 %", "recording": "94.12 %", "f1": "94.96 %"},
# }

# HERE = Path(__file__).resolve().parent
# MODEL_DIRS = [HERE / "models", HERE.parent / "models"]
# _model_cache = {}


# # ----------------------------------------------------------------------------
# # Loading models
# # ----------------------------------------------------------------------------
# class ClipToUnit(keras.layers.Layer):
#     """
#     Stand-in for the notebook's  Lambda(lambda image: tf.clip_by_value(image, 0, 1)).

#     A saved Lambda layer often cannot be loaded again ("could not infer the
#     shape of the Lambda's output"). This layer does exactly the same thing and
#     is used in its place whenever a model is loaded (it has no weights).
#     """

#     @classmethod
#     def from_config(cls, config):
#         return cls(**{k: config[k] for k in ("name", "trainable", "dtype") if k in config})

#     def call(self, inputs):
#         return tf.clip_by_value(inputs, 0.0, 1.0)

#     def compute_output_shape(self, input_shape):
#         return input_shape


# def load_keras_model(path):
#     """
#     Load a .keras model. If Keras cannot rebuild the notebook's Lambda layer,
#     load a temporary copy of the file in which that layer is replaced by
#     ClipToUnit (identical behaviour). The original file is never changed.
#     """
#     try:
#         return keras.models.load_model(path, compile=False, safe_mode=False)
#     except Exception as first_error:
#         if "Lambda" not in str(first_error):
#             raise
#     import json
#     import tempfile
#     import zipfile

#     fixed_path = None
#     try:
#         with zipfile.ZipFile(path) as zin:
#             config = json.loads(zin.read("config.json"))
#             for layer in config["config"]["layers"]:
#                 if layer["class_name"] == "Lambda":
#                     layer["registered_name"] = "Lambda"   # lets custom_objects take over
#             handle = tempfile.NamedTemporaryFile(suffix=".keras", delete=False)
#             handle.close()
#             fixed_path = handle.name
#             with zipfile.ZipFile(fixed_path, "w", zipfile.ZIP_STORED) as zout:
#                 for item in zin.infolist():
#                     data = zin.read(item.filename)
#                     if item.filename == "config.json":
#                         data = json.dumps(config).encode("utf-8")
#                     zout.writestr(item, data)
#         return keras.models.load_model(fixed_path, compile=False, safe_mode=False,
#                                        custom_objects={"Lambda": ClipToUnit})
#     finally:
#         if fixed_path and os.path.exists(fixed_path):
#             os.remove(fixed_path)


# def find_model_file(model_label):
#     for folder in MODEL_DIRS:
#         for name in MODEL_FILES[model_label]:
#             if (folder / name).exists():
#                 return folder / name
#     return None


# def available_models():
#     return [m for m in MODEL_FILES if find_model_file(m) is not None]


# def get_model(model_label):
#     if model_label not in _model_cache:
#         path = find_model_file(model_label)
#         if path is None:
#             raise gr.Error(f"Model file for '{model_label}' was not found in the 'models' folder.")
#         if "ResNet" in model_label and keras_hub is None:
#             raise gr.Error("keras-hub is required for ResNet18. Install it with: pip install keras-hub")
#         # safe_mode=False: the ResNet model contains a Lambda layer (clip to 0..1)
#         model = load_keras_model(path)
#         _model_cache[model_label] = model
#     return _model_cache[model_label]


# # ----------------------------------------------------------------------------
# # Signal processing (same steps as the notebook)
# # ----------------------------------------------------------------------------
# def read_signal(path):
#     """Return (signal, note) - the Drive-End vibration signal of a CWRU .mat file."""
#     mat = loadmat(path)
#     keys = [k for k in mat if k.endswith("DE_time")]
#     if not keys:
#         raise gr.Error("This file has no Drive-End signal (a variable ending with 'DE_time').")
#     note = ""
#     chosen = keys[0]
#     if len(keys) > 1:
#         stem = Path(path).stem
#         if stem.isdigit():
#             preferred = [k for k in keys if f"X{int(stem):03d}" in k]
#             if preferred:
#                 chosen = preferred[0]
#         note = f"The file contains {len(keys)} drive-end signals; used '{chosen}'."
#     return np.asarray(mat[chosen], dtype=np.float64).ravel(), note


# def make_windows(signal):
#     n = len(signal) // WINDOW_SIZE
#     if n == 0:
#         raise gr.Error(f"The signal is too short: at least {WINDOW_SIZE} samples are needed "
#                        f"(after conversion to 12 kHz).")
#     windows = signal[: n * WINDOW_SIZE].reshape(n, WINDOW_SIZE).astype(np.float32)
#     if n > MAX_WINDOWS:
#         windows = windows[np.linspace(0, n - 1, MAX_WINDOWS).astype(int)]
#     return windows, n


# def spectrogram(window):
#     """One window -> normalised log1p-STFT spectrogram of shape (65, 33)."""
#     _, _, zxx = stft(window, fs=TARGET_FS, nperseg=NPERSEG, noverlap=NOVERLAP)
#     spec = np.log1p(np.abs(zxx)).astype(np.float32)
#     return (spec - TRAIN_MIN) / (TRAIN_MAX - TRAIN_MIN)


# def model_input(specs, model_label):
#     """(N, 65, 33) -> the tensor each model expects."""
#     x = specs[..., np.newaxis].astype(np.float32)
#     if model_label == "Custom CNN":
#         x = tf.image.resize(x, (CNN_IMAGE_SIZE, CNN_IMAGE_SIZE), method="bilinear").numpy()
#     return x   # ResNet18 resizes to 224 x 224 inside the model


# # ----------------------------------------------------------------------------
# # Grad-CAM
# # ----------------------------------------------------------------------------
# def _last_conv(layers_or_model, preferred):
#     try:
#         return layers_or_model.get_layer(preferred)
#     except ValueError:
#         convs = [l for l in layers_or_model.layers if isinstance(l, keras.layers.Conv2D)]
#         return convs[-1]


# def build_gradcam_forward(model, model_label):
#     """Return forward(x) -> (feature_maps, predictions) for Grad-CAM."""
#     if model_label == "Custom CNN":
#         model(np.zeros((1, CNN_IMAGE_SIZE, CNN_IMAGE_SIZE, 1), np.float32), training=False)
#         conv = _last_conv(model, CNN_LAST_CONV)
#         # model.layers[-1].output (not model.output) works for a loaded Sequential model
#         cam_model = keras.Model(model.inputs, [conv.output, model.layers[-1].output])
#         return lambda x: cam_model(x, training=False)

#     # ResNet18: the convolution layer sits inside the backbone, so the model is
#     # cut in three pieces: [input ... preprocessing] -> [backbone, tapped at the
#     # last conv layer] -> [pooling + classification head].
#     model(np.zeros((1, 65, 33, 1), np.float32), training=False)
#     backbone = next(l for l in model.layers if "backbone" in l.name.lower())
#     position = model.layers.index(backbone)
#     before = keras.Model(model.inputs, model.layers[position - 1].output)
#     after = model.layers[position + 1:]
#     conv = _last_conv(backbone, RESNET_LAST_CONV)
#     inner = keras.Model(backbone.input, [conv.output, backbone.output])

#     def forward(x):
#         x = before(x, training=False)
#         feature_maps, y = inner(x, training=False)
#         for layer in after:
#             y = layer(y)
#         return feature_maps, y

#     return forward


# def grad_cam(forward, x, class_index):
#     x = tf.convert_to_tensor(x, tf.float32)
#     with tf.GradientTape() as tape:
#         feature_maps, predictions = forward(x)
#         score = predictions[:, class_index]
#     grads = tape.gradient(score, feature_maps)
#     weights = tf.reduce_mean(grads, axis=(0, 1, 2))
#     cam = tf.maximum(tf.reduce_sum(feature_maps[0] * weights, axis=-1), 0)
#     cam = cam / (tf.reduce_max(cam) + keras.backend.epsilon())
#     cam = tf.image.resize(cam[..., tf.newaxis], (65, 33), method="bilinear")
#     return cam.numpy().squeeze()


# # ----------------------------------------------------------------------------
# # Figures (dark navy + orange style, matches the interface)
# # ----------------------------------------------------------------------------
# FIG_BG = "#141B34"        # same as the cards
# FIG_TEXT = "#EEF2FF"
# FIG_MUTED = "#AEB6D6"
# FIG_GRID = "#2A3560"
# ORANGE = "#22D3EE"
# STEEL = "#818CF8"


# def _style_axis(ax, title, xlabel=None, ylabel=None):
#     ax.set_facecolor("#0C1228")
#     ax.set_title(title, color=FIG_TEXT, fontweight="bold", fontsize=11, pad=10)
#     if xlabel is not None:
#         ax.set_xlabel(xlabel, color=FIG_MUTED)
#     if ylabel is not None:
#         ax.set_ylabel(ylabel, color=FIG_MUTED)
#     ax.tick_params(colors=FIG_MUTED)
#     for spine in ax.spines.values():
#         spine.set_color(FIG_GRID)


# def _style_colorbar(cbar, label=None):
#     cbar.ax.tick_params(colors=FIG_MUTED)
#     cbar.outline.set_edgecolor(FIG_GRID)
#     if label:
#         cbar.set_label(label, color=FIG_MUTED)


# def explanation_figure(window, spec, cam, class_name):
#     """Three charts: vibration signal, STFT spectrogram, Grad-CAM overlay."""
#     fig = Figure(figsize=(15, 4.4), facecolor=FIG_BG)
#     ax1, ax2, ax3 = fig.subplots(1, 3)
#     t_ms = np.arange(len(window)) / TARGET_FS * 1000
#     extent = [0, len(window) / TARGET_FS, 0, TARGET_FS / 2]

#     ax1.plot(t_ms, window, lw=0.9, color=ORANGE)
#     _style_axis(ax1, "VIBRATION SIGNAL", "Time (ms)", "Acceleration")
#     ax1.grid(color=FIG_GRID, alpha=0.6)

#     im = ax2.imshow(spec, origin="lower", aspect="auto", cmap="viridis", extent=extent)
#     _style_axis(ax2, "STFT SPECTROGRAM", "Time (s)", "Frequency (Hz)")
#     _style_colorbar(fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03))

#     ax3.imshow(spec, origin="lower", aspect="auto", cmap="gray", extent=extent)
#     hm = ax3.imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.55,
#                     extent=extent, vmin=0, vmax=1)
#     _style_axis(ax3, f"GRAD-CAM: {class_name.upper()}", "Time (s)", "Frequency (Hz)")
#     _style_colorbar(fig.colorbar(hm, ax=ax3, fraction=0.046, pad=0.03), "Importance")

#     fig.tight_layout()
#     return fig


# def votes_figure(window_predictions, final):
#     """Fourth chart: how many windows voted for each class."""
#     fig = Figure(figsize=(15, 3.2), facecolor=FIG_BG)
#     ax = fig.subplots()
#     counts = [int((window_predictions == i).sum()) for i in range(len(CLASS_NAMES))]
#     colors = [ORANGE if i == final else STEEL for i in range(len(CLASS_NAMES))]
#     bars = ax.bar(CLASS_NAMES, counts, color=colors, width=0.55)
#     ax.bar_label(bars, padding=3, color=FIG_TEXT, fontweight="bold")
#     _style_axis(ax, "WINDOW VOTES (cyan = final decision)", None, "Number of windows")
#     ax.grid(axis="y", color=FIG_GRID, alpha=0.6)
#     ax.set_axisbelow(True)
#     ax.tick_params(axis="x", colors=FIG_TEXT)
#     ax.set_ylim(0, max(counts) * 1.2 + 1)
#     fig.tight_layout()
#     return fig


# # ----------------------------------------------------------------------------
# # The function behind the "Analyze" button
# # ----------------------------------------------------------------------------
# def diagnose(file, model_label, sampling_choice):
#     if file is None:
#         raise gr.Error("Please upload a .mat vibration recording first.")
#     if not model_label:
#         raise gr.Error("No trained model found. Put the .keras files into the 'models' folder.")
#     path = file if isinstance(file, str) else getattr(file, "name", str(file))

#     try:
#         signal, note = read_signal(path)
#     except gr.Error:
#         raise
#     except Exception as err:
#         raise gr.Error(f"Could not read this file: {err}")

#     original_fs = 48_000 if sampling_choice.startswith("48") else 12_000
#     if original_fs == 48_000:
#         signal = resample_poly(signal, up=1, down=4)

#     windows, total_windows = make_windows(signal)
#     specs = np.stack([spectrogram(w) for w in windows])
#     x = model_input(specs, model_label)

#     model = get_model(model_label)
#     probs = model.predict(x, batch_size=16, verbose=0)
#     window_pred = probs.argmax(axis=1)

#     votes = np.bincount(window_pred, minlength=len(CLASS_NAMES))
#     final = int(votes.argmax())                    # majority vote (as in the notebook)
#     mean_probs = probs.mean(axis=0)
#     agree = int(votes[final])

#     # Grad-CAM on the most confident window among those that voted for the final class
#     candidates = np.where(window_pred == final)[0]
#     best = int(candidates[np.argmax(probs[candidates, final])])
#     forward = build_gradcam_forward(model, model_label)
#     cam = grad_cam(forward, x[best:best + 1], final)
#     explanation = explanation_figure(windows[best], specs[best], cam, CLASS_NAMES[final])

#     if CLASS_NAMES[final] == "Normal":
#         verdict = '<div class="verdict verdict-ok">✅ HEALTHY BEARING &nbsp;·&nbsp; No fault detected</div>'
#     else:
#         verdict = (f'<div class="verdict verdict-fault">⚠️ FAULT DETECTED &nbsp;·&nbsp; '
#                    f'{CLASS_NAMES[final].upper()}</div>')

#     analysed = f"{len(windows)}" + (f" of {total_windows}" if total_windows > len(windows) else "")
#     rows = [
#         ("Selected Model", model_label),
#         ("Decision Rule", "Majority vote over windows"),
#         ("Windows Analysed", analysed),
#         ("Agreeing Windows", f"{agree}/{len(windows)} ({agree / len(windows):.0%})"),
#         ("Average Probability", f"{mean_probs[final]:.2%}"),
#         ("Sampling Rate Used", "48 kHz → 12 kHz" if original_fs == 48_000 else "12 kHz"),
#     ]
#     if note:
#         rows.append(("Note", note))
#     table = "| Parameter | Result |\n|:--|:--|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
#     summary = f"{verdict}\n\n### Diagnostic Information\n\n{table}"

#     label_output = {name: float(p) for name, p in zip(CLASS_NAMES, mean_probs)}
#     return label_output, summary, explanation, votes_figure(window_pred, final)


# # ----------------------------------------------------------------------------
# # User interface - dark navy + orange
# # ----------------------------------------------------------------------------
# READY_MODELS = available_models()
# MODEL_STATUS = (f"● {len(READY_MODELS)} OF {len(MODEL_FILES)} MODELS READY"
#                 if READY_MODELS else "● NO MODEL FILES FOUND")

# CUSTOM_CSS = r"""
# /* ==========================================================
#    BEARING AI - dark navy + orange
#    Every colour is defined once here and reused everywhere.
# ========================================================== */
# .gradio-container {
#     --bg: #0B1020;
#     --panel: #0F1630;
#     --card: #141B34;
#     --card2: #1B2444;
#     --border: #2A3560;
#     --text: #EEF2FF;
#     --muted: #AEB6D6;
#     --orange: #22D3EE;
#     --orange-hover: #67E8F9;
#     --steel: #818CF8;

#     max-width: 1500px !important;
#     margin: auto !important;
#     font-family: 'Segoe UI', Arial, sans-serif !important;

#     /* Gradio's own colour variables are mapped to the palette above */
#     --body-background-fill: var(--bg);
#     --body-text-color: var(--text);
#     --body-text-color-subdued: var(--muted);
#     --background-fill-primary: var(--card);
#     --background-fill-secondary: var(--card2);
#     --block-background-fill: var(--card);
#     --block-border-color: var(--border);
#     --block-border-width: 1px;
#     --block-label-background-fill: var(--card2);
#     --block-label-border-color: var(--border);
#     --block-label-text-color: var(--text);
#     --block-title-text-color: var(--text);
#     --block-info-text-color: var(--muted);
#     --border-color-primary: var(--border);
#     --border-color-accent: var(--orange);
#     --panel-background-fill: var(--card);
#     --panel-border-color: var(--border);
#     --input-background-fill: #090E1C;
#     --input-background-fill-focus: #090E1C;
#     --input-background-fill-hover: #090E1C;
#     --input-border-color: var(--border);
#     --input-border-color-focus: var(--orange);
#     --input-placeholder-color: #8A94B8;
#     --color-accent: var(--orange);
#     --color-accent-soft: rgba(34, 211, 238, 0.18);
#     --link-text-color: var(--orange);
#     --link-text-color-hover: var(--orange-hover);
#     --button-primary-background-fill: var(--orange);
#     --button-primary-background-fill-hover: var(--orange-hover);
#     --button-primary-text-color: #0B1020;
#     --button-primary-border-color: var(--orange);
#     --button-secondary-background-fill: var(--card2);
#     --button-secondary-background-fill-hover: #26325C;
#     --button-secondary-text-color: var(--text);
#     --button-secondary-border-color: var(--border);
#     --checkbox-label-background-fill: #090E1C;
#     --checkbox-label-background-fill-hover: #161F3E;
#     --checkbox-label-background-fill-selected: rgba(34, 211, 238, 0.20);
#     --checkbox-label-border-color: var(--border);
#     --checkbox-label-border-color-selected: var(--orange);
#     --checkbox-label-text-color: var(--text);
#     --checkbox-label-text-color-selected: #FFFFFF;
#     --checkbox-background-color: #090E1C;
#     --checkbox-border-color: var(--muted);
#     --table-even-background-fill: var(--card);
#     --table-odd-background-fill: var(--card2);
#     --table-border-color: var(--border);
#     --table-row-focus: var(--card2);
#     --shadow-drop: none;
#     --shadow-drop-lg: 0 6px 18px rgba(0, 0, 0, 0.35);
#     background: var(--bg) !important;
#     color: var(--text) !important;
# }

# body, html { background: #0B1020 !important; }

# /* ---------- generic text: always clearly visible ---------- */
# .gradio-container,
# .gradio-container .prose,
# .gradio-container .prose p,
# .gradio-container .prose li,
# .gradio-container .prose td,
# .gradio-container .prose th,
# .gradio-container .prose strong,
# .gradio-container label,
# .gradio-container label span,
# .gradio-container .block-title,
# .gradio-container .block-info {
#     color: var(--text) !important;
# }
# .gradio-container .prose h1,
# .gradio-container .prose h2,
# .gradio-container .prose h3 { color: #FFFFFF !important; }
# .gradio-container .prose h3 { font-size: 16px; margin-top: 14px; }
# .gradio-container label { font-weight: 700 !important; }
# .gradio-container .block-info,
# .gradio-container small { color: var(--muted) !important; }

# /* ---------- header ---------- */
# .top-header {
#     background: linear-gradient(135deg, #12193A 0%, #1A2750 100%) !important;
#     border: 1px solid var(--border) !important;
#     border-left: 5px solid var(--orange) !important;
#     border-radius: 16px !important;
#     padding: 26px 30px !important;
#     margin-bottom: 18px !important;
#     box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
# }
# .top-header h1 { color: #FFFFFF !important; font-size: 30px !important;
#                  font-weight: 800 !important; margin: 12px 0 6px !important; }
# .top-header p  { color: #CBD2EE !important; font-size: 14px !important; margin: 0 !important; }
# .header-tag {
#     display: inline-block; background: var(--orange); color: #0B1020;
#     padding: 6px 13px; border-radius: 20px; font-size: 11px;
#     font-weight: 800; letter-spacing: 1.2px;
# }
# .status-badge {
#     display: inline-block; border: 1px solid var(--orange); color: var(--orange);
#     background: rgba(34, 211, 238, 0.10); padding: 9px 16px; border-radius: 10px;
#     font-size: 12px; font-weight: 800; letter-spacing: 1px;
# }

# /* ---------- sidebar ---------- */
# .sidebar-panel {
#     background: var(--panel) !important;
#     border: 1px solid var(--border) !important;
#     border-radius: 17px !important;
#     padding: 24px !important;
#     min-height: 700px;
#     box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
# }
# .brand-name { color: #FFFFFF; font-size: 28px; font-weight: 850; letter-spacing: 1.5px; }
# .brand-name span { color: var(--orange); }
# .brand-line { height: 4px; width: 52px; background: var(--orange);
#               border-radius: 8px; margin: 12px 0 22px; }
# .sidebar-caption { color: var(--orange); font-size: 11px; font-weight: 800; letter-spacing: 2px; }
# .sidebar-title { color: #FFFFFF; font-size: 23px; line-height: 1.35; margin: 14px 0 10px; font-weight: 800; }
# .sidebar-text { color: #CBD2EE; font-size: 13px; line-height: 1.7; }
# .sidebar-info {
#     background: var(--card) !important; border: 1px solid var(--border);
#     border-radius: 12px; padding: 14px 16px; margin-top: 18px;
# }
# .sidebar-info h3 { color: #FFFFFF !important; font-size: 14px; margin: 0 0 8px; }
# .sidebar-info p  { color: #CBD2EE !important; font-size: 12.5px; line-height: 1.9; margin: 0; }
# .sidebar-info b  { color: var(--orange); }
# .sidebar-bottom { color: var(--muted); font-size: 11px; line-height: 1.8; margin-top: 22px; }
# .sidebar-bottom hr { border: none; border-top: 1px solid var(--border); margin-bottom: 12px; }

# /* ---------- workspace cards ---------- */
# .white-card {
#     background: var(--card) !important;
#     border: 1px solid var(--border) !important;
#     border-radius: 16px !important;
#     padding: 20px !important;
#     box-shadow: 0 6px 18px rgba(0, 0, 0, 0.30);
# }
# .section-heading { color: #FFFFFF; font-size: 17px; font-weight: 800; }
# .section-heading .num { color: var(--orange); margin-right: 10px; }
# .section-subtitle { color: var(--muted); font-size: 12.5px; margin-bottom: 8px; }

# /* ---------- inputs ---------- */
# .gradio-container input,
# .gradio-container textarea,
# .gradio-container [role="combobox"],
# .gradio-container select {
#     background: #090E1C !important;
#     color: var(--text) !important;
#     border: 1px solid var(--border) !important;
# }
# .gradio-container ul.options, .gradio-container .options {
#     background: #090E1C !important; border: 1px solid var(--border) !important;
# }
# .gradio-container .options li, .gradio-container .options li span { color: var(--text) !important; }
# .gradio-container .options li:hover, .gradio-container .options li.selected {
#     background: #26325C !important;
# }
# .gradio-container input::placeholder { color: #8A94B8 !important; }

# /* file upload */
# .gradio-container [data-testid="file-upload"],
# .gradio-container .upload-container,
# .gradio-container .file-preview,
# .gradio-container .dropzone {
#     background: #090E1C !important;
#     border: 2px dashed #3B4A80 !important;
#     border-radius: 12px !important;
# }
# .gradio-container [data-testid="file-upload"] *,
# .gradio-container .upload-container *,
# .gradio-container .file-preview * { color: var(--text) !important; }
# .gradio-container [data-testid="file-upload"]:hover { border-color: var(--orange) !important; }

# /* radio buttons */
# .gradio-container .wrap label.selected,
# .gradio-container label.selected {
#     background: rgba(34, 211, 238, 0.20) !important;
#     border-color: var(--orange) !important;
# }

# /* ---------- main button ---------- */
# .diagnose-btn {
#     background: var(--orange) !important; color: #0B1020 !important;
#     border: 1px solid var(--orange) !important; border-radius: 12px !important;
#     min-height: 56px !important; font-size: 15.5px !important;
#     font-weight: 850 !important; letter-spacing: 0.5px;
#     box-shadow: 0 6px 18px rgba(34, 211, 238, 0.28);
# }
# .diagnose-btn:hover { background: var(--orange-hover) !important; }

# /* ---------- verdict banner ---------- */
# .verdict { padding: 14px 18px; border-radius: 12px; font-size: 16px;
#            font-weight: 850; letter-spacing: 0.6px; margin-bottom: 6px; }
# .verdict-ok    { background: rgba(46, 204, 113, 0.16); border: 1px solid #2ECC71; color: #7DF0AD; }
# .verdict-fault { background: rgba(255, 138, 31, 0.16); border: 1px solid var(--orange); color: #FFC07A; }

# /* ---------- probability bars (gr.Label) ---------- */
# .gradio-container .output-class, .gradio-container .label-wrap,
# .gradio-container [class*="confidence"] { color: var(--text) !important; }
# .gradio-container .bar { background: var(--orange) !important; }
# .gradio-container .container { background: transparent !important; }

# /* ---------- tables ---------- */
# .gradio-container table { background: var(--card) !important; border: 1px solid var(--border) !important;
#                           border-radius: 10px; width: 100%; }
# .gradio-container th { background: var(--card2) !important; color: #FFFFFF !important;
#                        border-color: var(--border) !important; }
# .gradio-container td { color: var(--text) !important; border-color: var(--border) !important; }

# /* ---------- accordions ---------- */
# .gradio-container details, .gradio-container .accordion {
#     background: var(--card) !important; border: 1px solid var(--border) !important;
#     border-radius: 12px !important;
# }
# .gradio-container .label-wrap, .gradio-container .label-wrap span {
#     color: #FFFFFF !important; font-weight: 750 !important;
# }

# /* ---------- footer ---------- */
# .app-footer { text-align: center; padding: 22px; margin-top: 22px;
#               border-top: 1px solid var(--border); color: var(--muted); font-size: 12.5px; line-height: 1.9; }
# .app-footer strong { color: #FFFFFF; letter-spacing: 1px; }
# .app-footer span { color: var(--orange); }


# /* ---------- fixes: borders, bands, nested cards ---------- */
# .gradio-container .styler,
# .gradio-container .gr-group,
# .gradio-container .gr-group > .styler { background: transparent !important; gap: 10px !important; }
# .white-card, .sidebar-panel { overflow: visible !important; }
# .white-card .block, .sidebar-panel .block,
# .white-card .prose, .sidebar-panel .prose {
#     background: transparent !important;
#     border: none !important;
#     box-shadow: none !important;
# }
# .white-card .block.hide-container, .sidebar-panel .block { padding: 0 !important; }
# /* inputs/file/plot/label blocks: thin navy border instead of white */
# .white-card .block:has(> .upload-container),
# .white-card .block:has([data-testid="file-upload"]),
# .white-card .block:has(.plot-container),
# .white-card .block:has(.output-class) {
#     background: #090E1C !important;
#     border: 1px solid var(--border) !important;
#     border-radius: 12px !important;
# }
# .gradio-container .block { border-color: var(--border) !important; }
# .gradio-container .upload-container { border: 2px dashed #3B4A80 !important; background: #090E1C !important; }
# .gradio-container .upload-container:hover { border-color: var(--orange) !important; }
# .gradio-container .block-label, .gradio-container [data-testid="block-label"] {
#     background: var(--card2) !important; color: var(--text) !important;
#     border: 1px solid var(--border) !important;
# }
# .gradio-container .plot-container, .gradio-container .plot-container * { background-color: transparent; }


# /* ---------- fixes round 2: no card-in-card, no slate bands ---------- */
# .white-card .styler, .sidebar-panel .styler, .white-card > div, .sidebar-panel > div {
#     background: transparent !important; border: none !important; box-shadow: none !important;
# }
# .gradio-container .form, .white-card .form, .gradio-container fieldset {
#     background: transparent !important; border: none !important; box-shadow: none !important;
# }
# .white-card .block:has(input[type="radio"]), .white-card .block:has([role="listbox"]),
# .white-card .block:has(input[role="listbox"]) {
#     background: transparent !important; border: none !important;
# }
# .gradio-container .wrap label { background: #090E1C !important; color: var(--text) !important;
#     border: 1px solid var(--border) !important; }

# footer { display: none !important; }

# @media (max-width: 768px) {
#     .top-header { padding: 18px !important; }
#     .top-header h1 { font-size: 22px !important; }
#     .sidebar-panel { min-height: auto !important; }
#     .white-card { padding: 14px !important; }
# }
# """

# HOW_IT_WORKS = """
# ### Pipeline

# 1. Read the **Drive-End** accelerometer signal from the `.mat` file.
# 2. If the file is a **48 kHz** recording, convert it to **12 kHz** (as in training).
# 3. Cut the signal into non-overlapping windows of **2,048 samples**.
# 4. Compute the **STFT** (segment 128, overlap 64) and take `log(1 + |STFT|)`.
# 5. Scale with the **training-set** minimum and maximum.
# 6. Classify each window with the selected model and take a **majority vote** over all windows.
# 7. **Grad-CAM** highlights the time-frequency regions behind the decision (bright = important).

# ### Tip about the sampling rate

# Most fault recordings are 12 kHz. The *Normal* files (97 to 100) and the 48 kHz fault files were
# recorded at 48 kHz, so select "48 kHz" for them.
# """

# RESULTS = f"""
# ### Results measured on the test set (from the training notebook)

# | Model | Window-level accuracy | Recording-level accuracy | Recording-level macro F1 |
# |---|---|---|---|
# | Custom CNN | **{NOTEBOOK_RESULTS['Custom CNN']['window']}** | {NOTEBOOK_RESULTS['Custom CNN']['recording']} | {NOTEBOOK_RESULTS['Custom CNN']['f1']} |
# | ResNet18 (Transfer Learning) | **{NOTEBOOK_RESULTS['ResNet18 (Transfer Learning)']['window']}** | {NOTEBOOK_RESULTS['ResNet18 (Transfer Learning)']['recording']} | {NOTEBOOK_RESULTS['ResNet18 (Transfer Learning)']['f1']} |

# Window level = 886 test windows. Recording level = majority vote over the windows of each of the 17 test recordings.

# **Custom CNN per class (window level)**

# | Class | Precision | Recall | F1 |
# |---|---|---|---|
# | Ball Fault | 0.9050 | 0.9662 | 0.9346 |
# | Inner Race Fault | 0.9711 | 0.9958 | 0.9833 |
# | Normal | 1.0000 | 1.0000 | 1.0000 |
# | Outer Race Fault | 1.0000 | 0.9479 | 0.9733 |

# **ResNet18 per class (window level)**

# | Class | Precision | Recall | F1 |
# |---|---|---|---|
# | Ball Fault | 0.8738 | 0.8696 | 0.8717 |
# | Inner Race Fault | 0.9947 | 0.7966 | 0.8847 |
# | Normal | 1.0000 | 1.0000 | 1.0000 |
# | Outer Race Fault | 0.8333 | 0.9375 | 0.8824 |

# The data was split by **recording** (81 train, 17 validation, 17 test), so no recording appears
# in more than one split. The ResNet18 backbone was kept frozen (only the classification head was trained).
# """

# HEADER_HTML = f"""
# <div class="top-header">
#   <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:15px;">
#     <div>
#       <div class="header-tag">AI-POWERED PREDICTIVE MAINTENANCE</div>
#       <h1>Motor Bearing Fault Diagnosis</h1>
#       <p>Intelligent vibration analysis and deep learning-based fault identification
#          with explainable AI.</p>
#     </div>
#     <div class="status-badge">{MODEL_STATUS}</div>
#   </div>
# </div>
# """

# SIDEBAR_HTML = """
# <div class="brand-name">BEARING <span>AI</span></div>
# <div class="brand-line"></div>
# <div class="sidebar-caption">INTELLIGENT DIAGNOSTICS</div>
# <div class="sidebar-title">Smart Bearing<br>Monitoring</div>
# <div class="sidebar-text">
#   An intelligent diagnostic platform that analyses motor vibration signals to identify
#   bearing conditions using deep learning.
# </div>

# <div class="sidebar-info">
#   <h3>⚙ Diagnostic Pipeline</h3>
#   <p>
#     <b>01</b> &nbsp; Signal Acquisition<br>
#     <b>02</b> &nbsp; Resampling to 12 kHz<br>
#     <b>03</b> &nbsp; Windowing (2,048 samples)<br>
#     <b>04</b> &nbsp; STFT Spectrogram<br>
#     <b>05</b> &nbsp; Deep Learning<br>
#     <b>06</b> &nbsp; Majority-Vote Decision<br>
#     <b>07</b> &nbsp; Grad-CAM Explanation
#   </p>
# </div>

# <div class="sidebar-info">
#   <h3>◈ Bearing Conditions</h3>
#   <p>Normal<br>Ball Fault<br>Inner Race Fault<br>Outer Race Fault</p>
# </div>

# <div class="sidebar-bottom">
#   <hr>
#   DEEP LEARNING PROJECT<br>
#   CWRU VIBRATION DATA<br>
#   EXPLAINABLE ARTIFICIAL INTELLIGENCE
# </div>
# """


# def card_heading(number, title, subtitle):
#     return (f'<div class="section-heading"><span class="num">{number}</span>{title}</div>'
#             f'<div class="section-subtitle">{subtitle}</div>')


# # Gradio 6 takes theme / css in launch(); older versions take them in gr.Blocks(...)
# THEME = gr.themes.Base(primary_hue="orange", secondary_hue="blue", neutral_hue="slate")
# _style = {"theme": THEME, "css": CUSTOM_CSS}
# _blocks_params = inspect.signature(gr.Blocks.__init__).parameters
# BLOCKS_STYLE = {k: v for k, v in _style.items() if k in _blocks_params}
# LAUNCH_STYLE = {k: v for k, v in _style.items() if k not in _blocks_params}

# with gr.Blocks(title="BEARING AI | Fault Diagnosis", **BLOCKS_STYLE) as demo:

#     gr.HTML(HEADER_HTML)

#     if not READY_MODELS:
#         gr.Markdown("⚠️ **No model files found.** Copy `final_custom_cnn.keras` and "
#                     "`final_resnet18.keras` into the `models` folder next to `app.py`, then restart.")

#     with gr.Row(equal_height=False):

#         # ---------------- sidebar ----------------
#         with gr.Column(scale=3, min_width=240):
#             with gr.Group(elem_classes="sidebar-panel"):
#                 gr.HTML(SIDEBAR_HTML)

#         # ---------------- workspace ----------------
#         with gr.Column(scale=7, min_width=320):

#             with gr.Group(elem_classes="white-card"):
#                 gr.HTML(card_heading("01", "Upload Vibration Recording",
#                                      "Select a MATLAB recording to begin analysis."))
#                 file_in = gr.File(label="Choose CWRU .mat Recording",
#                                   file_types=[".mat"], type="filepath")
#                 fs_in = gr.Radio(
#                     ["12 kHz (most fault files)", "48 kHz (Normal files, 48k fault files)"],
#                     value="12 kHz (most fault files)",
#                     label="Sampling rate of the file",
#                     info="Normal files 97 to 100 and the 48 kHz fault files are converted to 12 kHz.")
#                 gr.HTML('<small>Required signal: Drive-End (DE_time)</small>')

#             with gr.Group(elem_classes="white-card"):
#                 gr.HTML(card_heading("02", "Model Configuration",
#                                      "Choose your trained deep learning architecture."))
#                 model_in = gr.Dropdown(READY_MODELS,
#                                        value=READY_MODELS[0] if READY_MODELS else None,
#                                        label="Deep Learning Model", interactive=True)

#             run_btn = gr.Button("⚡  ANALYZE BEARING CONDITION", variant="primary",
#                                 elem_classes="diagnose-btn")

#             with gr.Group(elem_classes="white-card"):
#                 gr.HTML(card_heading("03", "Diagnosis Results",
#                                      "Predicted bearing condition and class probabilities."))
#                 label_out = gr.Label(num_top_classes=len(CLASS_NAMES),
#                                      label="Classification Probabilities")
#                 text_out = gr.Markdown("### Awaiting Analysis\n\n"
#                                        "Upload a vibration recording and run the diagnosis "
#                                        "to view the results.")

#     # ---------------- explainable AI: the four charts ----------------
#     with gr.Group(elem_classes="white-card"):
#         gr.HTML(card_heading("04", "Explainable AI Analysis",
#                              "Vibration signal, STFT spectrogram and Grad-CAM explanation "
#                              "of the most confident window."))
#         plot_out = gr.Plot(show_label=False)

#     with gr.Group(elem_classes="white-card"):
#         gr.HTML(card_heading("05", "Window Voting",
#                              "How the individual windows of the recording voted."))
#         votes_out = gr.Plot(show_label=False)

#     with gr.Accordion("How the System Works", open=False):
#         gr.Markdown(HOW_IT_WORKS)

#     with gr.Accordion("Model Results (from the training notebook)", open=False):
#         gr.Markdown(RESULTS)

#     gr.HTML("""
#     <div class="app-footer">
#       <strong>BEARING <span>AI</span></strong><br>
#       Motor Bearing Fault Diagnosis System<br>
#       Deep Learning &nbsp;|&nbsp; Predictive Maintenance &nbsp;|&nbsp; Explainable AI
#     </div>
#     """)

#     run_btn.click(diagnose, [file_in, model_in, fs_in],
#                   [label_out, text_out, plot_out, votes_out])

# if __name__ == "__main__":
#     demo.launch(**LAUNCH_STYLE)
"""
Motor Bearing Fault Diagnosis - Gradio application
==================================================
Built to match the training notebook (bearing_fault_diagnosis.ipynb):

  .mat file -> Drive-End signal -> (48 kHz -> 12 kHz resample) -> 2,048-sample windows
  -> STFT (nperseg 128, overlap 64) -> log1p(|Z|) -> min-max with TRAINING limits
  -> Custom CNN (64x64)  or  ResNet18 (65x33, resized inside the model)
  -> majority vote over windows -> Grad-CAM explanation

Run:
    python app.py
Then open http://127.0.0.1:7860

Folder layout expected:
    app.py
    models/
        final_custom_cnn.keras      (or best_custom_cnn.keras)
        final_resnet18.keras        (or best_resnet18.keras)
"""
import inspect
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # quieter TensorFlow logs

from pathlib import Path

import gradio as gr
import keras
import matplotlib

matplotlib.use("Agg")
import numpy as np
import tensorflow as tf
from matplotlib.figure import Figure
from scipy.io import loadmat
from scipy.signal import resample_poly, stft

try:
    import keras_hub  # noqa: F401  (registers the ResNet layers needed to load the model)
except ImportError:
    keras_hub = None

# ----------------------------------------------------------------------------
# Settings copied from the notebook - do not change them, or the models
# will see different inputs than the ones they were trained on.
# ----------------------------------------------------------------------------
CLASS_NAMES = ["Ball Fault", "Inner Race Fault", "Normal", "Outer Race Fault"]  # label order
TARGET_FS = 12_000          # all signals are converted to 12 kHz
WINDOW_SIZE = 2048          # samples per window, no overlap
NPERSEG = 128               # STFT segment length
NOVERLAP = 64               # STFT overlap
TRAIN_MIN = 8.8215557e-13   # min of the log1p spectrograms in the TRAINING set
TRAIN_MAX = 1.3636278       # max of the log1p spectrograms in the TRAINING set
CNN_IMAGE_SIZE = 64         # Custom CNN input: 64 x 64 x 1
MAX_WINDOWS = 60            # at most 60 windows per file (keeps the app fast)

CNN_LAST_CONV = "conv2d_2"                 # Grad-CAM layer of the Custom CNN
RESNET_LAST_CONV = "stack3_block1_2_conv"  # Grad-CAM layer of ResNet18 (7 x 7 x 512)

MODEL_FILES = {
    "Custom CNN": ["final_custom_cnn.keras", "best_custom_cnn.keras"],
    "ResNet18 (Transfer Learning)": ["final_resnet18.keras", "best_resnet18.keras"],
}

# Results measured in the notebook (shown in the "Model results" tab)
NOTEBOOK_RESULTS = {
    "Custom CNN": {"window": "96.84 %", "recording": "94.12 %", "f1": "95.56 %"},
    "ResNet18 (Transfer Learning)": {"window": "88.83 %", "recording": "94.12 %", "f1": "94.96 %"},
}

HERE = Path(__file__).resolve().parent
MODEL_DIRS = [HERE / "models", HERE.parent / "models"]
_model_cache = {}


# ----------------------------------------------------------------------------
# Loading models
# ----------------------------------------------------------------------------
class ClipToUnit(keras.layers.Layer):
    """
    Stand-in for the notebook's  Lambda(lambda image: tf.clip_by_value(image, 0, 1)).

    A saved Lambda layer often cannot be loaded again ("could not infer the
    shape of the Lambda's output"). This layer does exactly the same thing and
    is used in its place whenever a model is loaded (it has no weights).
    """

    @classmethod
    def from_config(cls, config):
        return cls(**{k: config[k] for k in ("name", "trainable", "dtype") if k in config})

    def call(self, inputs):
        return tf.clip_by_value(inputs, 0.0, 1.0)

    def compute_output_shape(self, input_shape):
        return input_shape


def load_keras_model(path):
    """
    Load a .keras model. If Keras cannot rebuild the notebook's Lambda layer,
    load a temporary copy of the file in which that layer is replaced by
    ClipToUnit (identical behaviour). The original file is never changed.
    """
    try:
        return keras.models.load_model(path, compile=False, safe_mode=False)
    except Exception as first_error:
        if "Lambda" not in str(first_error):
            raise
    import json
    import tempfile
    import zipfile

    fixed_path = None
    try:
        with zipfile.ZipFile(path) as zin:
            config = json.loads(zin.read("config.json"))
            for layer in config["config"]["layers"]:
                if layer["class_name"] == "Lambda":
                    layer["registered_name"] = "Lambda"   # lets custom_objects take over
            handle = tempfile.NamedTemporaryFile(suffix=".keras", delete=False)
            handle.close()
            fixed_path = handle.name
            with zipfile.ZipFile(fixed_path, "w", zipfile.ZIP_STORED) as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == "config.json":
                        data = json.dumps(config).encode("utf-8")
                    zout.writestr(item, data)
        return keras.models.load_model(fixed_path, compile=False, safe_mode=False,
                                       custom_objects={"Lambda": ClipToUnit})
    finally:
        if fixed_path and os.path.exists(fixed_path):
            os.remove(fixed_path)


def find_model_file(model_label):
    for folder in MODEL_DIRS:
        for name in MODEL_FILES[model_label]:
            if (folder / name).exists():
                return folder / name
    return None


def available_models():
    return [m for m in MODEL_FILES if find_model_file(m) is not None]


def get_model(model_label):
    if model_label not in _model_cache:
        path = find_model_file(model_label)
        if path is None:
            raise gr.Error(f"Model file for '{model_label}' was not found in the 'models' folder.")
        if "ResNet" in model_label and keras_hub is None:
            raise gr.Error("keras-hub is required for ResNet18. Install it with: pip install keras-hub")
        # safe_mode=False: the ResNet model contains a Lambda layer (clip to 0..1)
        model = load_keras_model(path)
        _model_cache[model_label] = model
    return _model_cache[model_label]


# ----------------------------------------------------------------------------
# Signal processing (same steps as the notebook)
# ----------------------------------------------------------------------------
def read_signal(path):
    """Return (signal, note) - the Drive-End vibration signal of a CWRU .mat file."""
    mat = loadmat(path)
    keys = [k for k in mat if k.endswith("DE_time")]
    if not keys:
        raise gr.Error("This file has no Drive-End signal (a variable ending with 'DE_time').")
    note = ""
    chosen = keys[0]
    if len(keys) > 1:
        stem = Path(path).stem
        if stem.isdigit():
            preferred = [k for k in keys if f"X{int(stem):03d}" in k]
            if preferred:
                chosen = preferred[0]
        note = f"The file contains {len(keys)} drive-end signals; used '{chosen}'."
    return np.asarray(mat[chosen], dtype=np.float64).ravel(), note


def make_windows(signal):
    n = len(signal) // WINDOW_SIZE
    if n == 0:
        raise gr.Error(f"The signal is too short: at least {WINDOW_SIZE} samples are needed "
                       f"(after conversion to 12 kHz).")
    windows = signal[: n * WINDOW_SIZE].reshape(n, WINDOW_SIZE).astype(np.float32)
    if n > MAX_WINDOWS:
        windows = windows[np.linspace(0, n - 1, MAX_WINDOWS).astype(int)]
    return windows, n


def spectrogram(window):
    """One window -> normalised log1p-STFT spectrogram of shape (65, 33)."""
    _, _, zxx = stft(window, fs=TARGET_FS, nperseg=NPERSEG, noverlap=NOVERLAP)
    spec = np.log1p(np.abs(zxx)).astype(np.float32)
    return (spec - TRAIN_MIN) / (TRAIN_MAX - TRAIN_MIN)


def model_input(specs, model_label):
    """(N, 65, 33) -> the tensor each model expects."""
    x = specs[..., np.newaxis].astype(np.float32)
    if model_label == "Custom CNN":
        x = tf.image.resize(x, (CNN_IMAGE_SIZE, CNN_IMAGE_SIZE), method="bilinear").numpy()
    return x   # ResNet18 resizes to 224 x 224 inside the model


# ----------------------------------------------------------------------------
# Grad-CAM
# ----------------------------------------------------------------------------
def _last_conv(layers_or_model, preferred):
    try:
        return layers_or_model.get_layer(preferred)
    except ValueError:
        convs = [l for l in layers_or_model.layers if isinstance(l, keras.layers.Conv2D)]
        return convs[-1]


def build_gradcam_forward(model, model_label):
    """Return forward(x) -> (feature_maps, predictions) for Grad-CAM."""
    if model_label == "Custom CNN":
        model(np.zeros((1, CNN_IMAGE_SIZE, CNN_IMAGE_SIZE, 1), np.float32), training=False)
        conv = _last_conv(model, CNN_LAST_CONV)
        # model.layers[-1].output (not model.output) works for a loaded Sequential model
        cam_model = keras.Model(model.inputs, [conv.output, model.layers[-1].output])
        return lambda x: cam_model(x, training=False)

    # ResNet18: the convolution layer sits inside the backbone, so the model is
    # cut in three pieces: [input ... preprocessing] -> [backbone, tapped at the
    # last conv layer] -> [pooling + classification head].
    model(np.zeros((1, 65, 33, 1), np.float32), training=False)
    backbone = next(l for l in model.layers if "backbone" in l.name.lower())
    position = model.layers.index(backbone)
    before = keras.Model(model.inputs, model.layers[position - 1].output)
    after = model.layers[position + 1:]
    conv = _last_conv(backbone, RESNET_LAST_CONV)
    inner = keras.Model(backbone.input, [conv.output, backbone.output])

    def forward(x):
        x = before(x, training=False)
        feature_maps, y = inner(x, training=False)
        for layer in after:
            y = layer(y)
        return feature_maps, y

    return forward


def grad_cam(forward, x, class_index):
    x = tf.convert_to_tensor(x, tf.float32)
    with tf.GradientTape() as tape:
        feature_maps, predictions = forward(x)
        score = predictions[:, class_index]
    grads = tape.gradient(score, feature_maps)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.maximum(tf.reduce_sum(feature_maps[0] * weights, axis=-1), 0)
    cam = cam / (tf.reduce_max(cam) + keras.backend.epsilon())
    cam = tf.image.resize(cam[..., tf.newaxis], (65, 33), method="bilinear")
    return cam.numpy().squeeze()


# ----------------------------------------------------------------------------
# Figures (soft light theme style, matches the interface)
# ----------------------------------------------------------------------------
FIG_BG = "#FFFFFF"        # same as the cards
FIG_TEXT = "#432034"
FIG_MUTED = "#85596E"
FIG_GRID = "#F3CBD9"
ORANGE = "#D6336C"
STEEL = "#86D3A5"


def _style_axis(ax, title, xlabel=None, ylabel=None):
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, color=FIG_TEXT, fontweight="bold", fontsize=11, pad=10)
    if xlabel is not None:
        ax.set_xlabel(xlabel, color=FIG_MUTED)
    if ylabel is not None:
        ax.set_ylabel(ylabel, color=FIG_MUTED)
    ax.tick_params(colors=FIG_MUTED)
    for spine in ax.spines.values():
        spine.set_color(FIG_GRID)


def _style_colorbar(cbar, label=None):
    cbar.ax.tick_params(colors=FIG_MUTED)
    cbar.outline.set_edgecolor(FIG_GRID)
    if label:
        cbar.set_label(label, color=FIG_MUTED)


def explanation_figure(window, spec, cam, class_name):
    """Three charts: vibration signal, STFT spectrogram, Grad-CAM overlay."""
    fig = Figure(figsize=(15, 4.4), facecolor=FIG_BG)
    ax1, ax2, ax3 = fig.subplots(1, 3)
    t_ms = np.arange(len(window)) / TARGET_FS * 1000
    extent = [0, len(window) / TARGET_FS, 0, TARGET_FS / 2]

    ax1.plot(t_ms, window, lw=0.9, color=ORANGE)
    _style_axis(ax1, "VIBRATION SIGNAL", "Time (ms)", "Acceleration")
    ax1.grid(color=FIG_GRID, alpha=0.6)

    im = ax2.imshow(spec, origin="lower", aspect="auto", cmap="viridis", extent=extent)
    _style_axis(ax2, "STFT SPECTROGRAM", "Time (s)", "Frequency (Hz)")
    _style_colorbar(fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03))

    ax3.imshow(spec, origin="lower", aspect="auto", cmap="gray", extent=extent)
    hm = ax3.imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.55,
                    extent=extent, vmin=0, vmax=1)
    _style_axis(ax3, f"GRAD-CAM: {class_name.upper()}", "Time (s)", "Frequency (Hz)")
    _style_colorbar(fig.colorbar(hm, ax=ax3, fraction=0.046, pad=0.03), "Importance")

    fig.tight_layout()
    return fig


def votes_figure(window_predictions, final):
    """Fourth chart: how many windows voted for each class."""
    fig = Figure(figsize=(15, 3.2), facecolor=FIG_BG)
    ax = fig.subplots()
    counts = [int((window_predictions == i).sum()) for i in range(len(CLASS_NAMES))]
    colors = [ORANGE if i == final else STEEL for i in range(len(CLASS_NAMES))]
    bars = ax.bar(CLASS_NAMES, counts, color=colors, width=0.55)
    ax.bar_label(bars, padding=3, color=FIG_TEXT, fontweight="bold")
    _style_axis(ax, "WINDOW VOTES (dark bar = final decision)", None, "Number of windows")
    ax.grid(axis="y", color=FIG_GRID, alpha=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=FIG_TEXT)
    ax.set_ylim(0, max(counts) * 1.2 + 1)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# The function behind the "Analyze" button
# ----------------------------------------------------------------------------
def diagnose(file, model_label, sampling_choice):
    if file is None:
        raise gr.Error("Please upload a .mat vibration recording first.")
    if not model_label:
        raise gr.Error("No trained model found. Put the .keras files into the 'models' folder.")
    path = file if isinstance(file, str) else getattr(file, "name", str(file))

    try:
        signal, note = read_signal(path)
    except gr.Error:
        raise
    except Exception as err:
        raise gr.Error(f"Could not read this file: {err}")

    original_fs = 48_000 if sampling_choice.startswith("48") else 12_000
    if original_fs == 48_000:
        signal = resample_poly(signal, up=1, down=4)

    windows, total_windows = make_windows(signal)
    specs = np.stack([spectrogram(w) for w in windows])
    x = model_input(specs, model_label)

    model = get_model(model_label)
    probs = model.predict(x, batch_size=16, verbose=0)
    window_pred = probs.argmax(axis=1)

    votes = np.bincount(window_pred, minlength=len(CLASS_NAMES))
    final = int(votes.argmax())                    # majority vote (as in the notebook)
    mean_probs = probs.mean(axis=0)
    agree = int(votes[final])

    # Grad-CAM on the most confident window among those that voted for the final class
    candidates = np.where(window_pred == final)[0]
    best = int(candidates[np.argmax(probs[candidates, final])])
    forward = build_gradcam_forward(model, model_label)
    cam = grad_cam(forward, x[best:best + 1], final)
    explanation = explanation_figure(windows[best], specs[best], cam, CLASS_NAMES[final])

    if CLASS_NAMES[final] == "Normal":
        verdict = '<div class="verdict verdict-ok">✅ HEALTHY BEARING &nbsp;·&nbsp; No fault detected</div>'
    else:
        verdict = (f'<div class="verdict verdict-fault">⚠️ FAULT DETECTED &nbsp;·&nbsp; '
                   f'{CLASS_NAMES[final].upper()}</div>')

    analysed = f"{len(windows)}" + (f" of {total_windows}" if total_windows > len(windows) else "")
    rows = [
        ("Selected Model", model_label),
        ("Decision Rule", "Majority vote over windows"),
        ("Windows Analysed", analysed),
        ("Agreeing Windows", f"{agree}/{len(windows)} ({agree / len(windows):.0%})"),
        ("Average Probability", f"{mean_probs[final]:.2%}"),
        ("Sampling Rate Used", "48 kHz → 12 kHz" if original_fs == 48_000 else "12 kHz"),
    ]
    if note:
        rows.append(("Note", note))
    table = "| Parameter | Result |\n|:--|:--|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
    summary = f"{verdict}\n\n### Diagnostic Information\n\n{table}"

    label_output = {name: float(p) for name, p in zip(CLASS_NAMES, mean_probs)}
    return label_output, summary, explanation, votes_figure(window_pred, final)


# ----------------------------------------------------------------------------
# User interface - soft pastel pink, yellow and green
# ----------------------------------------------------------------------------
READY_MODELS = available_models()
MODEL_STATUS = (f"● {len(READY_MODELS)} OF {len(MODEL_FILES)} MODELS READY"
                if READY_MODELS else "● NO MODEL FILES FOUND")

CUSTOM_CSS = r"""
/* ==========================================================
   BEARING AI - soft pastel pink, yellow and green
   Every colour is defined once here and reused everywhere.
========================================================== */
.gradio-container {
    --bg: #FFF8F2;
    --panel: #FFEFE6;
    --card: #FFFFFF;
    --card2: #FFF0F5;
    --border: #F3CBD9;
    --text: #432034;
    --muted: #85596E;
    --orange: #D6336C;
    --orange-hover: #E64980;
    --steel: #86D3A5;

    max-width: 1500px !important;
    margin: auto !important;
    font-family: 'Segoe UI', Arial, sans-serif !important;

    /* Gradio's own colour variables are mapped to the palette above */
    --body-background-fill: var(--bg);
    --body-text-color: var(--text);
    --body-text-color-subdued: var(--muted);
    --background-fill-primary: var(--card);
    --background-fill-secondary: var(--card2);
    --block-background-fill: var(--card);
    --block-border-color: var(--border);
    --block-border-width: 1px;
    --block-label-background-fill: var(--card2);
    --block-label-border-color: var(--border);
    --block-label-text-color: var(--text);
    --block-title-text-color: var(--text);
    --block-info-text-color: var(--muted);
    --border-color-primary: var(--border);
    --border-color-accent: var(--orange);
    --panel-background-fill: var(--card);
    --panel-border-color: var(--border);
    --input-background-fill: #FFFFFF;
    --input-background-fill-focus: #FFFFFF;
    --input-background-fill-hover: #FFFFFF;
    --input-border-color: var(--border);
    --input-border-color-focus: var(--orange);
    --input-placeholder-color: #B58CA3;
    --color-accent: var(--orange);
    --color-accent-soft: rgba(214, 51, 108, 0.18);
    --link-text-color: var(--orange);
    --link-text-color-hover: var(--orange-hover);
    --button-primary-background-fill: var(--orange);
    --button-primary-background-fill-hover: var(--orange-hover);
    --button-primary-text-color: #FFFFFF;
    --button-primary-border-color: var(--orange);
    --button-secondary-background-fill: var(--card2);
    --button-secondary-background-fill-hover: #FFE3EC;
    --button-secondary-text-color: var(--text);
    --button-secondary-border-color: var(--border);
    --checkbox-label-background-fill: #FFFFFF;
    --checkbox-label-background-fill-hover: #FFF1C9;
    --checkbox-label-background-fill-selected: rgba(214, 51, 108, 0.20);
    --checkbox-label-border-color: var(--border);
    --checkbox-label-border-color-selected: var(--orange);
    --checkbox-label-text-color: var(--text);
    --checkbox-label-text-color-selected: #432034;
    --checkbox-background-color: #FFFFFF;
    --checkbox-border-color: var(--muted);
    --table-even-background-fill: var(--card);
    --table-odd-background-fill: var(--card2);
    --table-border-color: var(--border);
    --table-row-focus: var(--card2);
    --shadow-drop: none;
    --shadow-drop-lg: 0 6px 18px rgba(120, 60, 90, 0.14);
    background: var(--bg) !important;
    color: var(--text) !important;
}

body, html { background: #FFF8F2 !important; }

/* ---------- generic text: always clearly visible ---------- */
.gradio-container,
.gradio-container .prose,
.gradio-container .prose p,
.gradio-container .prose li,
.gradio-container .prose td,
.gradio-container .prose th,
.gradio-container .prose strong,
.gradio-container label,
.gradio-container label span,
.gradio-container .block-title,
.gradio-container .block-info {
    color: var(--text) !important;
}
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3 { color: #432034 !important; }
.gradio-container .prose h3 { font-size: 16px; margin-top: 14px; }
.gradio-container label { font-weight: 700 !important; }
.gradio-container .block-info,
.gradio-container small { color: var(--muted) !important; }

/* ---------- header ---------- */
.top-header {
    background: linear-gradient(135deg, #E3F6EA 0%, #FFD6E5 100%) !important;
    border: 1px solid var(--border) !important;
    border-left: 5px solid var(--orange) !important;
    border-radius: 16px !important;
    padding: 26px 30px !important;
    margin-bottom: 18px !important;
    box-shadow: 0 8px 24px rgba(120, 60, 90, 0.14);
}
.top-header h1 { color: #432034 !important; font-size: 30px !important;
                 font-weight: 800 !important; margin: 12px 0 6px !important; }
.top-header p  { color: #64405A !important; font-size: 14px !important; margin: 0 !important; }
.header-tag {
    display: inline-block; background: var(--orange); color: #FFFFFF;
    padding: 6px 13px; border-radius: 20px; font-size: 11px;
    font-weight: 800; letter-spacing: 1.2px;
}
.status-badge {
    display: inline-block; border: 1px solid var(--orange); color: var(--orange);
    background: rgba(214, 51, 108, 0.10); padding: 9px 16px; border-radius: 10px;
    font-size: 12px; font-weight: 800; letter-spacing: 1px;
}

/* ---------- sidebar ---------- */
.sidebar-panel {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 17px !important;
    padding: 24px !important;
    min-height: 700px;
    box-shadow: 0 8px 24px rgba(120, 60, 90, 0.14);
}
.brand-name { color: #432034; font-size: 28px; font-weight: 850; letter-spacing: 1.5px; }
.brand-name span { color: var(--orange); }
.brand-line { height: 4px; width: 52px; background: var(--orange);
              border-radius: 8px; margin: 12px 0 22px; }
.sidebar-caption { color: var(--orange); font-size: 11px; font-weight: 800; letter-spacing: 2px; }
.sidebar-title { color: #432034; font-size: 23px; line-height: 1.35; margin: 14px 0 10px; font-weight: 800; }
.sidebar-text { color: #64405A; font-size: 13px; line-height: 1.7; }
.sidebar-info {
    background: var(--card) !important; border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px; margin-top: 18px;
}
.sidebar-info h3 { color: #432034 !important; font-size: 14px; margin: 0 0 8px; }
.sidebar-info p  { color: #64405A !important; font-size: 12.5px; line-height: 1.9; margin: 0; }
.sidebar-info b  { color: var(--orange); }
.sidebar-bottom { color: var(--muted); font-size: 11px; line-height: 1.8; margin-top: 22px; }
.sidebar-bottom hr { border: none; border-top: 1px solid var(--border); margin-bottom: 12px; }

/* ---------- workspace cards ---------- */
.white-card {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 20px !important;
    box-shadow: 0 6px 18px rgba(120, 60, 90, 0.12);
}
.section-heading { color: #432034; font-size: 17px; font-weight: 800; }
.section-heading .num { color: var(--orange); margin-right: 10px; }
.section-subtitle { color: var(--muted); font-size: 12.5px; margin-bottom: 8px; }

/* ---------- inputs ---------- */
.gradio-container input,
.gradio-container textarea,
.gradio-container [role="combobox"],
.gradio-container select {
    background: #FFFFFF !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}
.gradio-container ul.options, .gradio-container .options {
    background: #FFFFFF !important; border: 1px solid var(--border) !important;
}
.gradio-container .options li, .gradio-container .options li span { color: var(--text) !important; }
.gradio-container .options li:hover, .gradio-container .options li.selected {
    background: #FFE3EC !important;
}
.gradio-container input::placeholder { color: #B58CA3 !important; }

/* file upload */
.gradio-container [data-testid="file-upload"],
.gradio-container .upload-container,
.gradio-container .file-preview,
.gradio-container .dropzone {
    background: #FFFFFF !important;
    border: 2px dashed #E58BAE !important;
    border-radius: 12px !important;
}
.gradio-container [data-testid="file-upload"] *,
.gradio-container .upload-container *,
.gradio-container .file-preview * { color: var(--text) !important; }
.gradio-container [data-testid="file-upload"]:hover { border-color: var(--orange) !important; }

/* radio buttons */
.gradio-container .wrap label.selected,
.gradio-container label.selected {
    background: rgba(214, 51, 108, 0.20) !important;
    border-color: var(--orange) !important;
}

/* ---------- main button ---------- */
.diagnose-btn {
    background: var(--orange) !important; color: #FFFFFF !important;
    border: 1px solid var(--orange) !important; border-radius: 12px !important;
    min-height: 56px !important; font-size: 15.5px !important;
    font-weight: 850 !important; letter-spacing: 0.5px;
    box-shadow: 0 6px 18px rgba(214, 51, 108, 0.28);
}
.diagnose-btn:hover { background: var(--orange-hover) !important; }

/* ---------- verdict banner ---------- */
.verdict { padding: 14px 18px; border-radius: 12px; font-size: 16px;
           font-weight: 850; letter-spacing: 0.6px; margin-bottom: 6px; }
.verdict-ok    { background: rgba(46, 158, 91, 0.16); border: 1px solid #2E9E5B; color: #1B6B3A; }
.verdict-fault { background: rgba(217, 164, 6, 0.16); border: 1px solid #D9A406; color: #8A4B00; }

/* ---------- probability bars (gr.Label) ---------- */
.gradio-container .output-class, .gradio-container .label-wrap,
.gradio-container [class*="confidence"] { color: var(--text) !important; }
.gradio-container .bar { background: var(--orange) !important; }
.gradio-container .container { background: transparent !important; }

/* ---------- tables ---------- */
.gradio-container table { background: var(--card) !important; border: 1px solid var(--border) !important;
                          border-radius: 10px; width: 100%; }
.gradio-container th { background: var(--card2) !important; color: #432034 !important;
                       border-color: var(--border) !important; }
.gradio-container td { color: var(--text) !important; border-color: var(--border) !important; }

/* ---------- accordions ---------- */
.gradio-container details, .gradio-container .accordion {
    background: var(--card) !important; border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}
.gradio-container .label-wrap, .gradio-container .label-wrap span {
    color: #432034 !important; font-weight: 750 !important;
}

/* ---------- footer ---------- */
.app-footer { text-align: center; padding: 22px; margin-top: 22px;
              border-top: 1px solid var(--border); color: var(--muted); font-size: 12.5px; line-height: 1.9; }
.app-footer strong { color: #432034; letter-spacing: 1px; }
.app-footer span { color: var(--orange); }


/* ---------- fixes: borders, bands, nested cards ---------- */
.gradio-container .styler,
.gradio-container .gr-group,
.gradio-container .gr-group > .styler { background: transparent !important; gap: 10px !important; }
.white-card, .sidebar-panel { overflow: visible !important; }
.white-card .block, .sidebar-panel .block,
.white-card .prose, .sidebar-panel .prose {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.white-card .block.hide-container, .sidebar-panel .block { padding: 0 !important; }
/* inputs/file/plot/label blocks: thin soft-pink border instead of white */
.white-card .block:has(> .upload-container),
.white-card .block:has([data-testid="file-upload"]),
.white-card .block:has(.plot-container),
.white-card .block:has(.output-class) {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}
.gradio-container .block { border-color: var(--border) !important; }
.gradio-container .upload-container { border: 2px dashed #E58BAE !important; background: #FFFFFF !important; }
.gradio-container .upload-container:hover { border-color: var(--orange) !important; }
.gradio-container .block-label, .gradio-container [data-testid="block-label"] {
    background: var(--card2) !important; color: var(--text) !important;
    border: 1px solid var(--border) !important;
}
.gradio-container .plot-container, .gradio-container .plot-container * { background-color: transparent; }


/* ---------- fixes round 2: no card-in-card, no slate bands ---------- */
.white-card .styler, .sidebar-panel .styler, .white-card > div, .sidebar-panel > div {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
.gradio-container .form, .white-card .form, .gradio-container fieldset {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
.white-card .block:has(input[type="radio"]), .white-card .block:has([role="listbox"]),
.white-card .block:has(input[role="listbox"]) {
    background: transparent !important; border: none !important;
}
.gradio-container .wrap label { background: #FFFFFF !important; color: var(--text) !important;
    border: 1px solid var(--border) !important; }

footer { display: none !important; }

@media (max-width: 768px) {
    .top-header { padding: 18px !important; }
    .top-header h1 { font-size: 22px !important; }
    .sidebar-panel { min-height: auto !important; }
    .white-card { padding: 14px !important; }
}
"""

HOW_IT_WORKS = """
### Pipeline

1. Read the **Drive-End** accelerometer signal from the `.mat` file.
2. If the file is a **48 kHz** recording, convert it to **12 kHz** (as in training).
3. Cut the signal into non-overlapping windows of **2,048 samples**.
4. Compute the **STFT** (segment 128, overlap 64) and take `log(1 + |STFT|)`.
5. Scale with the **training-set** minimum and maximum.
6. Classify each window with the selected model and take a **majority vote** over all windows.
7. **Grad-CAM** highlights the time-frequency regions behind the decision (bright = important).

### Tip about the sampling rate

Most fault recordings are 12 kHz. The *Normal* files (97 to 100) and the 48 kHz fault files were
recorded at 48 kHz, so select "48 kHz" for them.
"""

RESULTS = f"""
### Results measured on the test set (from the training notebook)

| Model | Window-level accuracy | Recording-level accuracy | Recording-level macro F1 |
|---|---|---|---|
| Custom CNN | **{NOTEBOOK_RESULTS['Custom CNN']['window']}** | {NOTEBOOK_RESULTS['Custom CNN']['recording']} | {NOTEBOOK_RESULTS['Custom CNN']['f1']} |
| ResNet18 (Transfer Learning) | **{NOTEBOOK_RESULTS['ResNet18 (Transfer Learning)']['window']}** | {NOTEBOOK_RESULTS['ResNet18 (Transfer Learning)']['recording']} | {NOTEBOOK_RESULTS['ResNet18 (Transfer Learning)']['f1']} |

Window level = 886 test windows. Recording level = majority vote over the windows of each of the 17 test recordings.

**Custom CNN per class (window level)**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Ball Fault | 0.9050 | 0.9662 | 0.9346 |
| Inner Race Fault | 0.9711 | 0.9958 | 0.9833 |
| Normal | 1.0000 | 1.0000 | 1.0000 |
| Outer Race Fault | 1.0000 | 0.9479 | 0.9733 |

**ResNet18 per class (window level)**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Ball Fault | 0.8738 | 0.8696 | 0.8717 |
| Inner Race Fault | 0.9947 | 0.7966 | 0.8847 |
| Normal | 1.0000 | 1.0000 | 1.0000 |
| Outer Race Fault | 0.8333 | 0.9375 | 0.8824 |

The data was split by **recording** (81 train, 17 validation, 17 test), so no recording appears
in more than one split. The ResNet18 backbone was kept frozen (only the classification head was trained).
"""

HEADER_HTML = f"""
<div class="top-header">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:15px;">
    <div>
      <div class="header-tag">AI-POWERED PREDICTIVE MAINTENANCE</div>
      <h1>Motor Bearing Fault Diagnosis</h1>
      <p>Intelligent vibration analysis and deep learning-based fault identification
         with explainable AI.</p>
    </div>
    <div class="status-badge">{MODEL_STATUS}</div>
  </div>
</div>
"""

SIDEBAR_HTML = """
<div class="brand-name">BEARING <span>AI</span></div>
<div class="brand-line"></div>
<div class="sidebar-caption">INTELLIGENT DIAGNOSTICS</div>
<div class="sidebar-title">Smart Bearing<br>Monitoring</div>
<div class="sidebar-text">
  An intelligent diagnostic platform that analyses motor vibration signals to identify
  bearing conditions using deep learning.
</div>

<div class="sidebar-info">
  <h3>⚙ Diagnostic Pipeline</h3>
  <p>
    <b>01</b> &nbsp; Signal Acquisition<br>
    <b>02</b> &nbsp; Resampling to 12 kHz<br>
    <b>03</b> &nbsp; Windowing (2,048 samples)<br>
    <b>04</b> &nbsp; STFT Spectrogram<br>
    <b>05</b> &nbsp; Deep Learning<br>
    <b>06</b> &nbsp; Majority-Vote Decision<br>
    <b>07</b> &nbsp; Grad-CAM Explanation
  </p>
</div>

<div class="sidebar-info">
  <h3>◈ Bearing Conditions</h3>
  <p>Normal<br>Ball Fault<br>Inner Race Fault<br>Outer Race Fault</p>
</div>

<div class="sidebar-bottom">
  <hr>
  DEEP LEARNING PROJECT<br>
  CWRU VIBRATION DATA<br>
  EXPLAINABLE ARTIFICIAL INTELLIGENCE
</div>
"""


def card_heading(number, title, subtitle):
    return (f'<div class="section-heading"><span class="num">{number}</span>{title}</div>'
            f'<div class="section-subtitle">{subtitle}</div>')


# Gradio 6 takes theme / css in launch(); older versions take them in gr.Blocks(...)
THEME = gr.themes.Base(primary_hue="pink", secondary_hue="green", neutral_hue="slate")
_style = {"theme": THEME, "css": CUSTOM_CSS}
_blocks_params = inspect.signature(gr.Blocks.__init__).parameters
BLOCKS_STYLE = {k: v for k, v in _style.items() if k in _blocks_params}
LAUNCH_STYLE = {k: v for k, v in _style.items() if k not in _blocks_params}

with gr.Blocks(title="BEARING AI | Fault Diagnosis", **BLOCKS_STYLE) as demo:

    gr.HTML(HEADER_HTML)

    if not READY_MODELS:
        gr.Markdown("⚠️ **No model files found.** Copy `final_custom_cnn.keras` and "
                    "`final_resnet18.keras` into the `models` folder next to `app.py`, then restart.")

    with gr.Row(equal_height=False):

        # ---------------- sidebar ----------------
        with gr.Column(scale=3, min_width=240):
            with gr.Group(elem_classes="sidebar-panel"):
                gr.HTML(SIDEBAR_HTML)

        # ---------------- workspace ----------------
        with gr.Column(scale=7, min_width=320):

            with gr.Group(elem_classes="white-card"):
                gr.HTML(card_heading("01", "Upload Vibration Recording",
                                     "Select a MATLAB recording to begin analysis."))
                file_in = gr.File(label="Choose CWRU .mat Recording",
                                  file_types=[".mat"], type="filepath")
                fs_in = gr.Radio(
                    ["12 kHz (most fault files)", "48 kHz (Normal files, 48k fault files)"],
                    value="12 kHz (most fault files)",
                    label="Sampling rate of the file",
                    info="Normal files 97 to 100 and the 48 kHz fault files are converted to 12 kHz.")
                gr.HTML('<small>Required signal: Drive-End (DE_time)</small>')

            with gr.Group(elem_classes="white-card"):
                gr.HTML(card_heading("02", "Model Configuration",
                                     "Choose your trained deep learning architecture."))
                model_in = gr.Dropdown(READY_MODELS,
                                       value=READY_MODELS[0] if READY_MODELS else None,
                                       label="Deep Learning Model", interactive=True)

            run_btn = gr.Button("⚡  ANALYZE BEARING CONDITION", variant="primary",
                                elem_classes="diagnose-btn")

            with gr.Group(elem_classes="white-card"):
                gr.HTML(card_heading("03", "Diagnosis Results",
                                     "Predicted bearing condition and class probabilities."))
                label_out = gr.Label(num_top_classes=len(CLASS_NAMES),
                                     label="Classification Probabilities")
                text_out = gr.Markdown("### Awaiting Analysis\n\n"
                                       "Upload a vibration recording and run the diagnosis "
                                       "to view the results.")

    # ---------------- explainable AI: the four charts ----------------
    with gr.Group(elem_classes="white-card"):
        gr.HTML(card_heading("04", "Explainable AI Analysis",
                             "Vibration signal, STFT spectrogram and Grad-CAM explanation "
                             "of the most confident window."))
        plot_out = gr.Plot(show_label=False)

    with gr.Group(elem_classes="white-card"):
        gr.HTML(card_heading("05", "Window Voting",
                             "How the individual windows of the recording voted."))
        votes_out = gr.Plot(show_label=False)

    with gr.Accordion("How the System Works", open=False):
        gr.Markdown(HOW_IT_WORKS)

    with gr.Accordion("Model Results (from the training notebook)", open=False):
        gr.Markdown(RESULTS)

    gr.HTML("""
    <div class="app-footer">
      <strong>BEARING <span>AI</span></strong><br>
      Motor Bearing Fault Diagnosis System<br>
      Deep Learning &nbsp;|&nbsp; Predictive Maintenance &nbsp;|&nbsp; Explainable AI
    </div>
    """)

    run_btn.click(diagnose, [file_in, model_in, fs_in],
                  [label_out, text_out, plot_out, votes_out])

if __name__ == "__main__":
    demo.launch(**LAUNCH_STYLE)