import pytest

from training.benchmark import benchmark


class Extractor:
    version = "test"
    feature_names = ("flag",)

    def fit(self, records):
        assert records == [{"flag": 0}, {"flag": 1}]
        self.fitted = True

    def transform(self, records):
        assert self.fitted
        return [[float(record["flag"])] for record in records]


class Candidate:
    def fit(self, features, labels):
        assert features == [[0.0], [1.0]]
        assert labels == [False, True]

    def predict(self, features):
        return [bool(row[0]) for row in features]


def score(expected, predicted):
    return {"accuracy": sum(a == b for a, b in zip(expected, predicted)) / len(expected)}


def test_benchmark_fits_only_on_training_rows():
    result = benchmark(
        worker_id="W2", candidate_name="test", extractor=Extractor(), candidate=Candidate(),
        train_records=[{"flag": 0}, {"flag": 1}], train_labels=[False, True],
        evaluation_records=[{"flag": 1}], evaluation_labels=[True], score=score,
    )
    assert result.training_rows == 2
    assert result.evaluation_rows == 1
    assert result.metrics == {"accuracy": 1.0}
    assert result.fit_seconds >= 0
    assert result.predict_seconds >= 0


def test_benchmark_rejects_misaligned_labels():
    with pytest.raises(ValueError, match="evaluation records and labels"):
        benchmark(
            worker_id="W2", candidate_name="test", extractor=Extractor(), candidate=Candidate(),
            train_records=[{"flag": 0}], train_labels=[False],
            evaluation_records=[{"flag": 1}], evaluation_labels=[], score=score,
        )
