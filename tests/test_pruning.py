from inferlane.optim.pruning import structured_prune_plan


def test_structured_prune_plan_filters_supported_modules():
    plan = structured_prune_plan(
        [
            ("features.0", "Conv2d"),
            ("norm", "BatchNorm2d"),
            ("head", "Linear"),
        ],
        0.25,
    )

    assert [target.name for target in plan] == ["features.0", "head"]
    assert all(target.sparsity == 0.25 for target in plan)
