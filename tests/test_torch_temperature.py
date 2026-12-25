import unittest
from unittest.mock import Mock, patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from gpt_oss.torch.model import TokenGenerator


class TemperatureTest(unittest.TestCase):
    def setUp(self):
        self.generator = TokenGenerator.__new__(TokenGenerator)
        self.generator.device = torch.device("cpu")
        self.generator.model = Mock(return_value=torch.tensor([[0.0, 4.0]]))

    def sample(self, temperature):
        return next(self.generator.generate([0], [], temperature, max_tokens=1))

    def test_invalid_temperatures_fail_before_inference(self):
        for value in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(temperature=value):
                with self.assertRaisesRegex(ValueError, "temperature"):
                    self.sample(value)
        self.generator.model.assert_not_called()

    def test_zero_is_greedy(self):
        self.assertEqual(self.sample(0.0), 1)

    def test_positive_temperature_samples(self):
        with patch.object(torch, "multinomial", return_value=torch.tensor([0])) as sample:
            self.assertEqual(self.sample(0.5), 0)
        expected = torch.softmax(torch.tensor([0.0, 8.0]), dim=-1)
        torch.testing.assert_close(sample.call_args.args[0], expected)
