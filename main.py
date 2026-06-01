"""Entry point for Project 2 - Data Classification Using AI."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from typing import TYPE_CHECKING
import webbrowser

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    from model_training import ModelResult
    from preprocessing import PreparedData

# Enable this flag if you want generated charts to open automatically.
AUTO_OPEN_CHARTS = True
# Prefer opening a single browser dashboard so a visible chart screen always appears.
OPEN_DASHBOARD_FIRST = True
# Keep this disabled by default because some IDE terminals freeze on plt.show().
SHOW_CHART_WINDOW = False
# Fallback interpreter used when VS Code launches from a broken local venv.
PREFERRED_INTERPRETER = Path("/usr/local/bin/python3")


def ensure_dependencies() -> bool:
    """Install required packages for the current interpreter when missing."""

    required_modules = {
        "numpy": "numpy",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "sklearn": "scikit-learn",
        "joblib": "joblib",
    }
    missing_install_names = [
        install_name
        for module_name, install_name in required_modules.items()
        if importlib.util.find_spec(module_name) is None
    ]

    if not missing_install_names:
        return True

    print("Missing dependencies detected for this Python interpreter:")
    print(", ".join(missing_install_names))

    requirements_path = Path(__file__).with_name("requirements.txt")
    install_command = [sys.executable, "-m", "pip", "install", "-r", str(requirements_path)]
    print("Installing dependencies automatically...")
    print(" ".join(install_command))

    result = subprocess.run(install_command, check=False)
    if result.returncode != 0:
        print("Automatic dependency install failed.")
        print("Run this manually in terminal:")
        print(f"{sys.executable} -m pip install -r {requirements_path}")
        return False

    return True


def relaunch_with_preferred_interpreter_if_needed() -> bool:
    """Relaunch script with a stable interpreter when current venv is broken."""

    if os.environ.get("PROJECT2_RELAUNCHED") == "1":
        return False

    current_executable = Path(sys.executable).expanduser()
    preferred_executable = PREFERRED_INTERPRETER.expanduser()
    running_from_local_venv = ".venv" in current_executable.parts

    if not running_from_local_venv:
        return False
    if not preferred_executable.exists():
        return False
    if preferred_executable == current_executable:
        return False

    print("\nDetected unstable local virtual environment interpreter.")
    print(f"Current interpreter: {current_executable}")
    print(f"Relaunching with: {preferred_executable}")

    relaunched_env = os.environ.copy()
    relaunched_env["PROJECT2_RELAUNCHED"] = "1"
    script_path = Path(__file__).resolve()
    result = subprocess.run(
        [str(preferred_executable), str(script_path)],
        cwd=str(script_path.parent),
        env=relaunched_env,
        check=False,
    )
    if result.returncode != 0:
        print(f"Relaunch failed with exit code: {result.returncode}")
    return True


def configure_chart_backend() -> None:
    """Ensure matplotlib uses an interactive backend for popup windows."""

    if not SHOW_CHART_WINDOW:
        return

    try:
        import matplotlib
    except ModuleNotFoundError:
        return

    backend = str(matplotlib.get_backend()).lower()
    non_interactive_backends = {
        "agg",
        "cairo",
        "pdf",
        "pgf",
        "ps",
        "svg",
        "template",
        "module://matplotlib_inline.backend_inline",
    }
    if backend not in non_interactive_backends:
        return

    backend_candidates = []
    if sys.platform == "darwin":
        backend_candidates.append("MacOSX")
    backend_candidates.extend(["TkAgg", "QtAgg"])

    for candidate in backend_candidates:
        try:
            matplotlib.use(candidate, force=True)
            print(f"Matplotlib backend set to {candidate} for popup charts.")
            return
        except Exception:  # pylint: disable=broad-except
            continue

    print("Could not enable an interactive matplotlib backend for popup charts.")


def print_header() -> None:
    """Print a clean console header for professional presentation."""

    print("=" * 72)
    print("Project 2 - Data Classification Using AI")
    print("Internship Portfolio Project")
    print("=" * 72)


def print_model_results(model_results: dict[str, ModelResult]) -> None:
    """Display evaluation metrics for all trained models."""

    print("\nModel Evaluation Summary")
    print("-" * 72)
    for name, result in model_results.items():
        print(f"{name:<20} Accuracy: {result.accuracy:.4f} ({result.accuracy * 100:.2f}%)")


def print_sample_predictions(
    sample_rows: pd.DataFrame,
    predictions: np.ndarray,
    label_encoder: LabelEncoder | None,
) -> None:
    """Display sample predictions in a professional tabular format."""

    print("\nSample Prediction Results")
    print("-" * 72)

    display_df = sample_rows.copy()

    if label_encoder is not None:
        encoded_predictions = predictions.astype(int)
        decoded_predictions = label_encoder.inverse_transform(encoded_predictions)
        display_df["Predicted Class (Encoded)"] = encoded_predictions
        display_df["Predicted Class (Label)"] = decoded_predictions
    else:
        display_df["Predicted Class (Label)"] = predictions

    print(display_df.to_string(index=False))


def print_data_overview(dataframe: pd.DataFrame, target_column: str) -> None:
    """Print lightweight dataset exploration output for quick inspection."""

    print("\nDataset Overview")
    print("-" * 72)
    print("Preview (first 5 rows):")
    print(dataframe.head().to_string(index=False))

    print("\nStatistical Summary:")
    print(dataframe.describe(include="all").to_string())

    print("\nClass Counts:")
    print(dataframe[target_column].value_counts().to_string())


def save_trained_model(best_model: ModelResult, prepared_data: PreparedData, output_dir: str = "models") -> Path:
    """Persist best model and metadata for later inference or deployment."""

    import joblib

    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    model_path = output_path / "best_model.joblib"

    model_artifact = {
        "model_name": best_model.model_name,
        "estimator": best_model.estimator,
        "feature_names": prepared_data.feature_names,
        "class_names": prepared_data.class_names,
        "label_encoder": prepared_data.label_encoder,
        "accuracy": best_model.accuracy,
    }
    joblib.dump(model_artifact, model_path)
    return model_path


def save_classification_report(best_model: ModelResult, output_dir: str = "outputs/reports") -> Path:
    """Write best-model classification report to a text artifact."""

    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    report_path = output_path / "classification_report.txt"

    report_contents = (
        f"Best Model: {best_model.model_name}\n"
        f"Accuracy: {best_model.accuracy:.4f} ({best_model.accuracy * 100:.2f}%)\n\n"
        "Classification Report\n"
        f"{'-' * 72}\n"
        f"{best_model.report}\n"
    )
    report_path.write_text(report_contents, encoding="utf-8")
    return report_path


def open_file_in_default_viewer(file_path: Path) -> bool:
    """Open a file using the system's default application."""

    resolved_path = file_path.expanduser().resolve()

    if not resolved_path.exists():
        print(f"Skipping open (file not found): {resolved_path}")
        return False

    try:
        command: list[str]
        if sys.platform == "darwin":
            command = ["open", str(resolved_path)]
        elif sys.platform.startswith("win"):
            command = ["cmd", "/c", "start", "", str(resolved_path)]
        else:
            command = ["xdg-open", str(resolved_path)]

        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"Opened: {resolved_path}")
            return True

        print(f"Open command failed ({result.returncode}) for: {resolved_path}")
        if result.stderr.strip():
            print(f"Open stderr: {result.stderr.strip()}")
        return False
    except Exception as exc:  # pylint: disable=broad-except
        print(f"Could not open file automatically ({resolved_path}): {exc}")
        return False


def create_chart_dashboard(file_paths: list[Path], output_dir: str = "outputs") -> Path | None:
    """Create a single HTML dashboard to view all generated charts in one browser window."""

    resolved_paths: list[Path] = []
    for file_path in file_paths:
        resolved_path = file_path.expanduser().resolve()
        if resolved_path.exists():
            resolved_paths.append(resolved_path)

    if not resolved_paths:
        return None

    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    dashboard_path = output_path / "charts_dashboard.html"

    image_tags = []
    for chart_path in resolved_paths:
        image_tags.append(
            f"""
            <section class="card">
              <h2>{chart_path.stem.replace("_", " ").title()}</h2>
              <img src="{chart_path.name}" alt="{chart_path.stem}">
            </section>
            """
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Project 2 Charts</title>
  <style>
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f7f7fb;
      color: #111;
    }}
    .wrap {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 24px;
    }}
    h1 {{
      margin: 0 0 18px;
      font-size: 28px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
    }}
    .card {{
      background: white;
      border: 1px solid #e3e3e8;
      border-radius: 10px;
      padding: 14px;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
    }}
    h2 {{
      margin: 0 0 10px;
      font-size: 16px;
      font-weight: 700;
    }}
    img {{
      width: 100%;
      height: auto;
      border-radius: 8px;
      display: block;
    }}
  </style>
</head>
<body>
  <main class="wrap">
    <h1>Classification Model Evaluation</h1>
    <div class="grid">
      {''.join(image_tags)}
    </div>
  </main>
</body>
</html>"""

    dashboard_path.write_text(html, encoding="utf-8")
    return dashboard_path


def open_chart_dashboard(file_paths: list[Path]) -> bool:
    """Open chart dashboard in browser as fallback when popup charts fail."""

    dashboard_path = create_chart_dashboard(file_paths)
    if dashboard_path is None:
        print("Could not build chart dashboard (no chart files found).")
        return False

    try:
        dashboard_uri = dashboard_path.as_uri()
        opened = webbrowser.open(dashboard_uri, new=2, autoraise=True)
        if opened:
            print(f"Opened browser dashboard: {dashboard_path}")
            return True
    except Exception as exc:  # pylint: disable=broad-except
        print(f"Browser dashboard open failed: {exc}")

    print("Falling back to system file opener for dashboard...")
    return open_file_in_default_viewer(dashboard_path)

def show_charts_in_popup(file_paths: list[Path]) -> bool:
    """Display generated charts in a blocking matplotlib popup window."""

    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("Matplotlib is not installed; popup chart window is unavailable.")
        return False

    backend = str(matplotlib.get_backend()).lower()
    non_interactive_backends = {
        "agg",
        "cairo",
        "pdf",
        "pgf",
        "ps",
        "svg",
        "template",
        "module://matplotlib_inline.backend_inline",
    }
    if backend in non_interactive_backends:
        print(
            "Popup chart window is unavailable "
            f"(non-interactive backend: {matplotlib.get_backend()})."
        )
        print("Use an interactive backend such as TkAgg/QtAgg in your VS Code Python setup.")
        return False

    resolved_paths = []
    for file_path in file_paths:
        resolved_path = file_path.expanduser().resolve()
        if resolved_path.exists():
            resolved_paths.append(resolved_path)

    if not resolved_paths:
        print("No chart files found to display in popup window.")
        return False

    figure, axes = plt.subplots(1, len(resolved_paths), figsize=(6 * len(resolved_paths), 5))
    if len(resolved_paths) == 1:
        axes = [axes]

    for axis, chart_path in zip(axes, resolved_paths):
        image_array = plt.imread(str(chart_path))
        axis.imshow(image_array)
        axis.set_title(chart_path.stem.replace("_", " ").title())
        axis.axis("off")

    figure.suptitle("Classification Model Evaluation (close this window to finish)")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show(block=True)
    return True


def run_pipeline() -> None:
    """Execute full AI classification workflow."""

    # Import heavy ML modules lazily so users see startup feedback immediately.
    from model_training import (
        predict_samples,
        select_best_model,
        train_and_evaluate_models,
    )
    from preprocessing import load_dataset, preprocess_data, split_data
    from visualization import (
        plot_class_distribution,
        plot_confusion_matrix,
        plot_feature_scatter,
    )

    print_header()
    print("Initializing pipeline and loading dataset...", flush=True)

    dataset_path = Path("dataset/iris.csv")
    target_column = "species"

    raw_df = load_dataset(dataset_path)

    class_distribution_path = plot_class_distribution(raw_df, target_column)
    feature_scatter_path = plot_feature_scatter(raw_df, target_column)

    prepared_data = preprocess_data(raw_df, target_column)

    x_train, x_test, y_train, y_test = split_data(
        prepared_data.features,
        prepared_data.target,
        test_size=0.2,
        random_state=42,
    )

    model_results = train_and_evaluate_models(
        x_train,
        x_test,
        y_train,
        y_test,
        prepared_data.class_names,
    )

    best_model = select_best_model(model_results)
    saved_model_path = save_trained_model(best_model, prepared_data)
    saved_report_path = save_classification_report(best_model)
    confusion_matrix_path = plot_confusion_matrix(
        best_model.confusion_mat,
        prepared_data.class_names,
        best_model.model_name,
    )

    print(f"\nDataset Loaded: {dataset_path}")
    print(f"Total Rows: {len(raw_df)}")
    print(f"Features Used: {prepared_data.feature_names}")
    print_data_overview(raw_df, target_column)
    print_model_results(model_results)

    print("\nBest Model")
    print("-" * 72)
    print(f"Name: {best_model.model_name}")
    print(f"Accuracy: {best_model.accuracy:.4f} ({best_model.accuracy * 100:.2f}%)")

    print("\nConfusion Matrix")
    print("-" * 72)
    print(best_model.confusion_mat)

    print("\nClassification Report")
    print("-" * 72)
    print(best_model.report)

    sample_rows = x_test.head(5)
    sample_predictions = predict_samples(best_model.estimator, sample_rows)
    print_sample_predictions(sample_rows, sample_predictions, prepared_data.label_encoder)

    print("\nClassification Model Evaluation")
    print("-" * 72)
    print(f"Class Distribution: {class_distribution_path}")
    print(f"Feature Scatter: {feature_scatter_path}")
    print(f"Confusion Matrix: {confusion_matrix_path}")
    print(f"Saved Model: {saved_model_path}")
    print(f"Saved Report: {saved_report_path}")
    chart_paths = [class_distribution_path, feature_scatter_path, confusion_matrix_path]

    if AUTO_OPEN_CHARTS:
        if OPEN_DASHBOARD_FIRST:
            print("\nOpening chart dashboard in browser...")
            dashboard_opened = open_chart_dashboard(chart_paths)
            if not dashboard_opened:
                print("Dashboard open failed. Trying image files individually...")
                opened_any = False
                for chart_path in chart_paths:
                    opened_any = open_file_in_default_viewer(chart_path) or opened_any
                if not opened_any:
                    print("Could not open charts automatically.")
        else:
            print("\nOpening charts in your default image viewer...")
            opened_any = False
            for chart_path in chart_paths:
                opened_any = open_file_in_default_viewer(chart_path) or opened_any
            if not opened_any:
                print("Direct image open did not succeed. Trying browser dashboard...")
                open_chart_dashboard(chart_paths)

    if SHOW_CHART_WINDOW:
        print("\nOpening matplotlib chart window...")
        popup_opened = show_charts_in_popup(chart_paths)
        if not popup_opened:
            print("Popup chart window did not open. Opening browser dashboard instead...")
            open_chart_dashboard(chart_paths)


def main() -> None:
    """Wrap execution with user-friendly exception handling."""

    print("Starting Project 2... please wait.", flush=True)
    print(f"Interpreter: {sys.executable}")
    print(f"Script: {Path(__file__).resolve()}")

    if relaunch_with_preferred_interpreter_if_needed():
        return

    if not ensure_dependencies():
        return

    configure_chart_backend()

    try:
        # Import here so the startup line is shown before heavier module imports.
        from preprocessing import PreprocessingError
    except ModuleNotFoundError as exc:
        print(f"Dependency Error: missing package '{exc.name}'.")
        print("Install dependencies with: python3 -m pip install -r requirements.txt")
        return

    try:
        run_pipeline()
    except FileNotFoundError as exc:
        print(f"File Error: {exc}")
    except PreprocessingError as exc:
        print(f"Preprocessing Error: {exc}")
    except ModuleNotFoundError as exc:
        print(f"Dependency Error: missing package '{exc.name}'.")
        print("Install dependencies with: python3 -m pip install -r requirements.txt")
    except ValueError as exc:
        print(f"Validation Error: {exc}")
    except Exception as exc:  # pylint: disable=broad-except
        print(f"Unexpected Error: {exc}")


if __name__ == "__main__":
    main()
