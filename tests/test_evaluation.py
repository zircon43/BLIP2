import numpy as np
import pytest
import torch

from bridgebench.data import split_images
from bridgebench.metrics import bootstrap, paired_bootstrap_difference, per_image_metrics, summarize


def test_partition_has_no_image_leakage_and_is_reproducible():
    ids = [str(i) for i in range(160)]
    a, b = split_images(ids), split_images(ids)
    assert [len(a[k]) for k in a] == [96, 32, 32]
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    groups = [set(v.tolist()) for v in a.values()]
    assert len(set.union(*groups)) == 160
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    with pytest.raises(ValueError):
        split_images(["same", "same"])


def test_perfect_predictions_and_image_cluster_bootstrap():
    torch.manual_seed(3)
    y = torch.randn(12, 32, 8)
    values = per_image_metrics(y, y, torch.zeros(8))
    assert len(values["sse"]) == 12
    assert summarize(values)["centered_nmse"] == 0
    assert summarize(values)["cosine"] == pytest.approx(1)
    assert bootstrap(values)["centered_nmse_ci95"] == [0., 0.]
    assert paired_bootstrap_difference(values, values) == [0., 0.]


def test_mean_prediction_can_have_misleading_high_cosine():
    torch.manual_seed(7)
    mean = torch.ones(8)*100
    y = mean+torch.randn(12, 32, 8)
    prediction = mean.expand_as(y)
    result = summarize(per_image_metrics(prediction, y, mean))
    assert result["cosine"] > .99
    assert result["centered_nmse"] == pytest.approx(1.)
    assert result["centered_cosine"] == 0


def test_nonfinite_and_wrong_shapes_rejected():
    with pytest.raises(ValueError):
        per_image_metrics(torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(3))
    y = torch.zeros(2, 4, 3)
    y[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        per_image_metrics(y, y, torch.zeros(3))


def test_query_templates_are_removed_from_image_dependent_metric():
    torch.manual_seed(8)
    query_mean = torch.randn(32, 8)*100
    targets = query_mean+torch.randn(12, 32, 8)
    prediction = query_mean.expand_as(targets)
    global_centered = summarize(per_image_metrics(prediction, targets, query_mean.mean(0)))
    query_centered = summarize(per_image_metrics(prediction, targets, query_mean))
    assert global_centered["centered_nmse"] < .001
    assert query_centered["centered_nmse"] == pytest.approx(1.)
