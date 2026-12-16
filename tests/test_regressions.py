import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from efficientnet import BlockDecoder, EfficientNet, efficientnet


class _ModelCreated(Exception):
    pass


def _load_cifar_main():
    path = ROOT / 'examples' / 'cifar' / 'main.py'
    spec = importlib.util.spec_from_file_location('cifar_main_under_test', path)
    module = importlib.util.module_from_spec(spec)
    apex = types.ModuleType('apex')
    apex.amp = types.SimpleNamespace()
    with mock.patch.dict(sys.modules, {'apex': apex}):
        spec.loader.exec_module(module)
    return module


class EfficientNetRegressionTests(unittest.TestCase):
    def test_block_decoder_round_trip_and_real_model_forward(self):
        blocks, global_params = efficientnet(
            width_coefficient=1.0,
            depth_coefficient=1.0,
            dropout_rate=0.2,
            image_size=32,
            num_classes=3,
        )
        encoded = BlockDecoder.encode(blocks)
        decoded = BlockDecoder.decode(encoded)
        self.assertEqual(decoded, blocks)
        self.assertEqual(BlockDecoder.encode(decoded), encoded)
        self.assertIsInstance(blocks[0].stride, int)

        model = EfficientNet(blocks, global_params).eval()
        with torch.no_grad():
            outputs = model(torch.zeros(1, 3, 32, 32))
        self.assertEqual(tuple(outputs.shape), (1, 3))

    def test_cifar_pretrained_branch_uses_default_num_classes(self):
        module = _load_cifar_main()
        with mock.patch.object(
            sys, 'argv', ['main.py', 'data', '--arch', 'efficientnet-b0', '--pretrained']
        ):
            args = module.parser.parse_args()
        args.distributed = False
        calls = []

        def fake_from_pretrained(model_name, *args, **kwargs):
            kwargs.setdefault('num_classes', 1000)
            calls.append((model_name, kwargs))
            raise _ModelCreated()

        with mock.patch.object(
            module.EfficientNet, 'from_pretrained', new=fake_from_pretrained
        ):
            with self.assertRaises(_ModelCreated):
                module.main_worker(None, 0, args)

        self.assertEqual(
            calls,
            [('efficientnet-b0', {'advprop': False, 'num_classes': 1000})],
        )


if __name__ == '__main__':
    unittest.main()