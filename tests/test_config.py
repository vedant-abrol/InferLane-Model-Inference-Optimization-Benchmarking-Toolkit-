import pytest

from inferlane.config import ExperimentConfig
from inferlane.utils import parse_shape


def test_experiment_config_from_mapping():
    cfg = ExperimentConfig.from_mapping(
        {
            "name": "vit-b16-int8",
            "arch": "vit_b_16",
            "input_shape": [1, 3, 224, 224],
            "optimization": {"quant": "int8", "prune": 0.1},
        }
    )

    assert cfg.optimization.quant == "int8"
    assert cfg.input_shape == (1, 3, 224, 224)


def test_parse_shape_validates_positive_dimensions():
    assert parse_shape("1,3,224,224") == (1, 3, 224, 224)
    with pytest.raises(ValueError):
        parse_shape("1,0,224,224")
