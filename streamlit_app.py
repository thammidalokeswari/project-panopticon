"""
Project Panopticon — Streamlit research dashboard.

This application analyzes numerical telemetry CSV files. It does not capture
webcam video, monitor students live, or establish misconduct. All model outputs
are research indicators for human review only.
"""

from pathlib import Path
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "output"

VIDEO_FILE = DATA_DIR / "video_telemetry.csv"
EVENTS_FILE = DATA_DIR / "system_events.csv"

RANDOM_STATE = 42
MATCH_TOLERANCE = pd.Timedelta(milliseconds=500)

FEATURE_COLUMNS = [
    "eye_gaze_angle",
    "audio_db",
    "tab_switches",
    "gaze_rolling_10s",
    "audio_rolling_10s",
]

st.set_page_config(
    page_title="Project Panopticon",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def require_columns(frame: pd.DataFrame, required: set[str], filename: str) -> None:
    """Raise a readable error if a required CSV column is missing."""
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {', '.join(sorted(missing))}"
        )


def read_input_frames(video_source, events_source):
    """Read uploaded CSVs or the default CSV files in the project's data folder."""
    video = pd.read_csv(video_source)
    events = pd.read_csv(events_source)
    return video, events


def prepare_data(video_source, events_source):
    """
    Clean the input CSVs, create rolling features, and match event rows to
    telemetry using the same nearest-timestamp/500 ms rule as project_panopticon.py.
    """
    video, events = read_input_frames(video_source, events_source)

    require_columns(
        video,
        {"timestamp", "eye_gaze_angle", "audio_db"},
        "video_telemetry.csv",
    )
    require_columns(
        events,
        {"timestamp", "tab_switches", "is_cheating"},
        "system_events.csv",
    )

    video["timestamp"] = pd.to_datetime(video["timestamp"], errors="coerce")
    events["timestamp"] = pd.to_datetime(events["timestamp"], errors="coerce")

    for column in ("eye_gaze_angle", "audio_db"):
        video[column] = pd.to_numeric(video[column], errors="coerce")

    for column in ("tab_switches", "is_cheating"):
        events[column] = pd.to_numeric(events[column], errors="coerce")

    original_event_count = len(events)

    # Remove invalid events, non-binary labels, and duplicate event records.
    events = events.dropna(
        subset=["timestamp", "tab_switches", "is_cheating"]
    )
    events = events[events["is_cheating"].isin([0, 1])]
    events = (
        events.drop_duplicates()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    removed_event_rows = original_event_count - len(events)

    # Clean and interpolate the numerical telemetry.
    video = video.dropna(subset=["timestamp"]).sort_values("timestamp")
    video = (
        video.drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )

    video[["eye_gaze_angle", "audio_db"]] = (
        video[["eye_gaze_angle", "audio_db"]]
        .interpolate(method="linear", limit_direction="both")
        .ffill()
        .bfill()
    )

    if video.empty:
        raise ValueError("The video telemetry CSV has no valid timestamp rows.")

    if events.empty:
        raise ValueError("The system events CSV has no valid labelled event rows.")

    if video[["eye_gaze_angle", "audio_db"]].isna().any().any():
        raise ValueError(
            "Telemetry columns contain no usable values after cleaning."
        )

    # Rolling window is 10 rows, approximately 10 seconds only at 1 Hz sampling.
    features = video.copy()
    features["gaze_rolling_10s"] = (
        features["eye_gaze_angle"].rolling(window=10, min_periods=1).mean()
    )
    features["audio_rolling_10s"] = (
        features["audio_db"].rolling(window=10, min_periods=1).mean()
    )

    # Keep this matching rule aligned with the supplied research script.
    matched = pd.merge_asof(
        events.sort_values("timestamp"),
        features.sort_values("timestamp"),
        on="timestamp",
        direction="nearest",
        tolerance=MATCH_TOLERANCE,
        suffixes=("_event", "_video"),
    )

    matched_count = int(matched["eye_gaze_angle"].notna().sum())

    model_data = matched.dropna(
        subset=FEATURE_COLUMNS + ["is_cheating"]
    ).copy()
    model_data = model_data[model_data["is_cheating"].isin([0, 1])].copy()
    model_data["is_cheating"] = model_data["is_cheating"].astype(int)
    model_data = (
        model_data.sort_values("timestamp")
        .reset_index(drop=True)
    )

    cleaning_summary = {
        "video_rows_after_cleaning": len(video),
        "event_rows_after_cleaning": len(events),
        "event_rows_removed": removed_event_rows,
        "matched_events": matched_count,
        "unmatched_events": len(events) - matched_count,
        "model_ready_rows": len(model_data),
    }

    return video, events, features, matched, model_data, cleaning_summary


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def chronological_split(model_data: pd.DataFrame):
    """Split by unique timestamps to avoid a timestamp crossing the split."""
    unique_times = (
        model_data["timestamp"]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    if len(unique_times) < 2:
        raise ValueError("At least two unique event timestamps are required.")

    split_index = int(len(unique_times) * 0.80)
    split_index = min(max(split_index, 1), len(unique_times) - 1)
    cutoff = unique_times.iloc[split_index]

    train = model_data[model_data["timestamp"] < cutoff].copy()
    test = model_data[model_data["timestamp"] >= cutoff].copy()

    if set(train["timestamp"]).intersection(set(test["timestamp"])):
        raise RuntimeError("Timestamp overlap found between training and test data.")

    return train, test, cutoff


def train_and_evaluate(model_data: pd.DataFrame, threshold: float):
    """Train the Random Forest and return evaluation results and predictions."""
    if len(model_data) < 30:
        raise ValueError(
            "Evaluation requires at least 30 matched labelled events. "
            f"Only {len(model_data)} are currently available."
        )

    train, test, cutoff = chronological_split(model_data)

    if train["is_cheating"].nunique() < 2:
        raise ValueError(
            "The chronological training set contains only one label class. "
            "More verified examples of both classes are needed."
        )

    if test.empty or test["is_cheating"].nunique() < 2:
        raise ValueError(
            "The chronological test set is empty or contains only one label "
            "class. More verified examples of both classes are needed."
        )

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        min_samples_leaf=2,
    )

    model.fit(train[FEATURE_COLUMNS], train["is_cheating"])

    test_labels = test["is_cheating"].astype(int)
    positive_class_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(test[FEATURE_COLUMNS])[
        :, positive_class_index
    ]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(test_labels, predictions),
        "precision": precision_score(
            test_labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            test_labels, predictions, zero_division=0
        ),
        "average_precision": average_precision_score(
            test_labels, probabilities
        ),
        "confusion_matrix": confusion_matrix(
            test_labels, predictions, labels=[0, 1]
        ),
        "classification_report": classification_report(
            test_labels,
            predictions,
            labels=[0, 1],
            target_names=["Label 0", "Label 1"],
            output_dict=True,
            zero_division=0,
        ),
    }

    predictions_frame = test[
        ["timestamp", "is_cheating"]
    ].copy()
    predictions_frame["predicted_probability_label_1"] = probabilities
    predictions_frame["predicted_label_at_selected_threshold"] = predictions
    predictions_frame["threshold"] = threshold

    precision_curve, recall_curve, curve_thresholds = precision_recall_curve(
        test_labels, probabilities
    )

    return {
        "model": model,
        "train": train,
        "test": test,
        "cutoff": cutoff,
        "metrics": metrics,
        "predictions": predictions_frame,
        "probabilities": probabilities,
        "test_labels": test_labels,
        "precision_curve": precision_curve,
        "recall_curve": recall_curve,
        "curve_thresholds": curve_thresholds,
    }


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------

st.title("Project Panopticon")
st.caption("Telemetry-based examination-integrity research prototype")

st.warning(
    "**Research-use limitation:** This application analyzes uploaded numerical "
    "CSV telemetry. It does not capture webcam video or monitor students live. "
    "A model score is not proof of misconduct and must never be used alone for "
    "disciplinary decisions. Labels in the input CSV must be independently "
    "verified."
)

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Choose a module",
        [
            "Overview & data upload",
            "Telemetry visualizations",
            "Model evaluation",
            "Processed data & reports",
        ],
    )

    st.divider()
    st.caption("Project Panopticon research prototype")


# The user may upload both CSVs. If neither is uploaded, the app uses data/*.csv.
with st.sidebar:
    st.subheader("Input data")
    uploaded_video = st.file_uploader(
        "Upload video_telemetry.csv",
        type=["csv"],
        key="video_csv",
    )
    uploaded_events = st.file_uploader(
        "Upload system_events.csv",
        type=["csv"],
        key="events_csv",
    )

if bool(uploaded_video) != bool(uploaded_events):
    st.error(
        "Please upload both CSV files, or remove the uploaded file(s) to use "
        "the default files in the project's data folder."
    )
    st.stop()

if uploaded_video is not None and uploaded_events is not None:
    video_source = uploaded_video
    events_source = uploaded_events
    data_source_label = "Uploaded CSV files"
else:
    video_source = VIDEO_FILE
    events_source = EVENTS_FILE
    data_source_label = "Project data folder"

if not VIDEO_FILE.exists() and uploaded_video is None:
    st.error(
        "Could not find data/video_telemetry.csv. Add the file to the data "
        "folder or upload both CSV files using the sidebar."
    )
    st.stop()

if not EVENTS_FILE.exists() and uploaded_events is None:
    st.error(
        "Could not find data/system_events.csv. Add the file to the data "
        "folder or upload both CSV files using the sidebar."
    )
    st.stop()

try:
    (
        video,
        events,
        features,
        matched,
        model_data,
        cleaning_summary,
    ) = prepare_data(video_source, events_source)
except Exception as exc:
    st.error(f"Could not prepare the input data: {exc}")
    st.stop()


# ---------------------------------------------------------------------------
# Module 1 — Overview and data upload
# ---------------------------------------------------------------------------

if page == "Overview & data upload":
    st.header("1. Overview & data upload")
    st.write(
        "The system combines eye-gaze and audio telemetry with examination "
        "system events, creates rolling numerical features, and prepares a "
        "labelled dataset for research evaluation."
    )

    st.info(f"Current data source: **{data_source_label}**")

    col1, col2, col3 = st.columns(3)
    col1.metric("Video telemetry rows", f"{len(video):,}")
    col2.metric("System event rows", f"{len(events):,}")
    col3.metric("Matched labelled rows", f"{len(model_data):,}")

    st.subheader("Data preparation summary")
    st.dataframe(
        pd.DataFrame(
            [
                {"Check": "Video rows after cleaning",
                 "Value": cleaning_summary["video_rows_after_cleaning"]},
                {"Check": "Event rows after cleaning",
                 "Value": cleaning_summary["event_rows_after_cleaning"]},
                {"Check": "Invalid/duplicate event rows removed",
                 "Value": cleaning_summary["event_rows_removed"]},
                {"Check": "Events matched within 500 ms",
                 "Value": cleaning_summary["matched_events"]},
                {"Check": "Events not matched",
                 "Value": cleaning_summary["unmatched_events"]},
                {"Check": "Rows ready for model evaluation",
                 "Value": cleaning_summary["model_ready_rows"]},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Required CSV columns")
    st.markdown(
        """
        **video_telemetry.csv**
        - `timestamp`
        - `eye_gaze_angle`
        - `audio_db`

        **system_events.csv**
        - `timestamp`
        - `tab_switches`
        - `is_cheating` (binary labels: 0 or 1)
        """
    )

    st.subheader("Label distribution")
    st.dataframe(
        events["is_cheating"].value_counts()
        .sort_index()
        .rename_axis("is_cheating")
        .reset_index(name="count"),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Preview of cleaned event data")
    st.dataframe(events.head(10), use_container_width=True)


# ---------------------------------------------------------------------------
# Module 2 — Telemetry visualizations
# ---------------------------------------------------------------------------

elif page == "Telemetry visualizations":
    st.header("2. Telemetry visualizations")
    st.write(
        "These charts describe the supplied numerical telemetry over time. "
        "They do not independently establish suspicious behaviour."
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Eye-gaze angle over time")
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(features["timestamp"], features["eye_gaze_angle"], linewidth=0.8)
        ax.set_xlabel("Timestamp")
        ax.set_ylabel("Eye-gaze angle")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Audio level over time")
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(features["timestamp"], features["audio_db"], linewidth=0.8)
        ax.set_xlabel("Timestamp")
        ax.set_ylabel("Audio level (dB)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Rolling telemetry features")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(
        features["timestamp"],
        features["gaze_rolling_10s"],
        label="10-row rolling gaze mean",
    )
    ax.plot(
        features["timestamp"],
        features["audio_rolling_10s"],
        label="10-row rolling audio mean",
    )
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Rolling mean")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "The rolling window contains 10 rows. It is approximately 10 seconds "
        "only when telemetry is sampled at about 1 Hz."
    )


# ---------------------------------------------------------------------------
# Module 3 — Model evaluation
# ---------------------------------------------------------------------------

elif page == "Model evaluation":
    st.header("3. Model evaluation")
    st.write(
        "A Random Forest is trained on the first 80% of unique event timestamps "
        "and evaluated on the later 20%. The threshold changes the classification "
        "of model probabilities; it does not change the trained model."
    )

    threshold = st.slider(
        "Prediction threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="A row is assigned label 1 when its predicted probability is at "
             "least this value.",
    )

    if st.button("Train Random Forest and evaluate", type="primary"):
        try:
            result = train_and_evaluate(model_data, threshold)
            st.session_state["panopticon_result"] = result
            st.session_state["panopticon_threshold"] = threshold
        except Exception as exc:
            st.error(str(exc))

    result = st.session_state.get("panopticon_result")

    if result is None:
        st.info(
            "Select a threshold and click **Train Random Forest and evaluate** "
            "to run the evaluation."
        )
    else:
        # If the slider changed after the previous run, explain that a new run
        # is needed to apply that threshold to the displayed metrics.
        evaluated_threshold = st.session_state.get("panopticon_threshold", 0.50)
        if threshold != evaluated_threshold:
            st.warning(
                "The threshold has changed. Click the evaluation button again "
                "to refresh the metrics for the selected threshold."
            )

        metrics = result["metrics"]
        st.caption(
            f"Evaluation currently shown at threshold {evaluated_threshold:.2f}. "
            f"Training cutoff: {result['cutoff']}"
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        c2.metric("Precision", f"{metrics['precision']:.3f}")
        c3.metric("Recall", f"{metrics['recall']:.3f}")
        c4.metric("Average precision", f"{metrics['average_precision']:.3f}")

        st.subheader("Confusion matrix")
        cm = metrics["confusion_matrix"]
        cm_frame = pd.DataFrame(
            cm,
            index=["Actual label 0", "Actual label 1"],
            columns=["Predicted label 0", "Predicted label 1"],
        )
        st.dataframe(cm_frame, use_container_width=True)

        st.subheader("Precision–Recall curve")
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(
            result["recall_curve"],
            result["precision_curve"],
            label=f"Average precision = {metrics['average_precision']:.3f}",
        )
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision–Recall Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Classification report")
        report_frame = pd.DataFrame(metrics["classification_report"]).transpose()
        st.dataframe(report_frame, use_container_width=True)

        st.subheader("Feature importance")
        importance_frame = pd.DataFrame(
            {
                "Feature": FEATURE_COLUMNS,
                "Importance": result["model"].feature_importances_,
            }
        ).sort_values("Importance", ascending=False)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(
            importance_frame["Feature"][::-1],
            importance_frame["Importance"][::-1],
        )
        ax.set_xlabel("Feature importance")
        ax.set_title("Random Forest feature importance")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Threshold comparison")
        comparison_rows = []
        for comparison_threshold in (0.50, 0.90):
            comparison_predictions = (
                result["probabilities"] >= comparison_threshold
            ).astype(int)
            comparison_rows.append(
                {
                    "Threshold": comparison_threshold,
                    "Accuracy": accuracy_score(
                        result["test_labels"], comparison_predictions
                    ),
                    "Precision": precision_score(
                        result["test_labels"],
                        comparison_predictions,
                        zero_division=0,
                    ),
                    "Recall": recall_score(
                        result["test_labels"],
                        comparison_predictions,
                        zero_division=0,
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(comparison_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download prediction results CSV",
            data=result["predictions"].to_csv(index=False).encode("utf-8"),
            file_name="panopticon_prediction_results.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Module 4 — Processed data and reports
# ---------------------------------------------------------------------------

elif page == "Processed data & reports":
    st.header("4. Processed data & reports")

    st.subheader("Matched event-to-telemetry data")
    st.write(
        "This table contains event records matched to the nearest telemetry "
        "timestamp within the 500 ms tolerance."
    )
    st.dataframe(matched.head(100), use_container_width=True)

    st.download_button(
        "Download processed matched events CSV",
        data=matched.to_csv(index=False).encode("utf-8"),
        file_name="processed_matched_events.csv",
        mime="text/csv",
    )

    summary = pd.DataFrame(
        [
            {"Metric": key, "Value": value}
            for key, value in cleaning_summary.items()
        ]
    )
    st.subheader("Run summary")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.download_button(
        "Download run summary CSV",
        data=summary.to_csv(index=False).encode("utf-8"),
        file_name="panopticon_run_summary.csv",
        mime="text/csv",
    )

    if "panopticon_result" in st.session_state:
        result = st.session_state["panopticon_result"]
        st.subheader("Latest model evaluation summary")
        latest_summary = pd.DataFrame(
            [
                {"Metric": "Accuracy",
                 "Value": result["metrics"]["accuracy"]},
                {"Metric": "Precision",
                 "Value": result["metrics"]["precision"]},
                {"Metric": "Recall",
                 "Value": result["metrics"]["recall"]},
                {"Metric": "Average precision",
                 "Value": result["metrics"]["average_precision"]},
                {"Metric": "Training rows",
                 "Value": len(result["train"])},
                {"Metric": "Test rows",
                 "Value": len(result["test"])},
                {"Metric": "Training cutoff",
                 "Value": str(result["cutoff"])},
                {"Metric": "Threshold",
                 "Value": st.session_state.get("panopticon_threshold", 0.50)},
            ]
        )
        st.dataframe(
            latest_summary,
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download model evaluation summary CSV",
            data=latest_summary.to_csv(index=False).encode("utf-8"),
            file_name="panopticon_model_evaluation_summary.csv",
            mime="text/csv",
        )

st.divider()
st.caption(
    "Project Panopticon is a research prototype. Validate data labels, "
    "sampling assumptions, timestamp matching, and model performance before "
    "interpreting any result. Human review is essential."
)
