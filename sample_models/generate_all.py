"""Regenerate all model artifacts (V1 classifier is left untouched)."""
import export_regression_onnx
import train_classifier_v2
import train_regression


def main():
    train_classifier_v2.main()
    train_regression.main()
    export_regression_onnx.main()


if __name__ == "__main__":
    main()
