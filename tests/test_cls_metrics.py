"""Unit tests for detailed classification report serialization."""

from pipelines.shared.metrics import compute_detailed_classification_report


def test_detailed_report_perfect_predictions():
    class_names = ["A", "B"]
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    report = compute_detailed_classification_report(y_true, y_pred, class_names)

    assert report["n"] == 4
    assert report["overall"]["accuracy"] == 1.0
    assert report["overall"]["precision"] == 1.0
    assert report["overall"]["recall"] == 1.0
    assert report["overall"]["f1"] == 1.0

    assert len(report["per_class"]) == 2
    assert report["per_class"][0] == {
        "class": "A",
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "support": 2,
    }
    assert report["per_class"][1]["class"] == "B"
    assert report["per_class"][1]["support"] == 2

    cm = report["confusion_matrix_normalized"]
    assert cm["labels"] == ["A", "B"]
    assert cm["matrix"] == [[1.0, 0.0], [0.0, 1.0]]


def test_detailed_report_row_normalized_confusion():
    class_names = ["A", "B"]
    # Two A samples: one correct, one predicted as B → row A = [0.5, 0.5]
    # Two B samples: both correct → row B = [0.0, 1.0]
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    report = compute_detailed_classification_report(y_true, y_pred, class_names)

    assert report["confusion_matrix_normalized"]["matrix"] == [[0.5, 0.5], [0.0, 1.0]]
    assert report["overall"]["accuracy"] == 0.75
    assert report["per_class"][0]["support"] == 2
    assert report["per_class"][0]["recall"] == 0.5


def test_detailed_report_empty_predictions():
    class_names = ["A", "B", "C"]
    report = compute_detailed_classification_report([], [], class_names)

    assert report["n"] == 0
    assert report["overall"] == {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert len(report["per_class"]) == 3
    assert all(row["support"] == 0 for row in report["per_class"])
    assert report["confusion_matrix_normalized"]["matrix"] == [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
