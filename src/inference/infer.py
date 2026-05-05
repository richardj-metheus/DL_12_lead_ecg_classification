"""
NOT IN USE
"""
import argparse


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference with a registered MLflow model")
    p.add_argument("--model-uri",    required=True,
                   help="MLflow model URI, e.g. models:/baseline_resnet@champion or runs:/<id>/model")
    p.add_argument("--input-path",   required=True,
                   help="Path to ECG file(s) to classify")
    p.add_argument("--output-path",  default="artifacts/predictions.csv",
                   help="Where to write prediction results")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Skeleton:
    # 1. model = mlflow.pyfunc.load_model(args.model_uri)
    # 2. ecg = load_and_preprocess(args.input_path)
    # 3. preds = model.predict(ecg)
    # 4. Save preds to args.output_path

    raise NotImplementedError("Inference not yet implemented")


if __name__ == "__main__":
    main()
