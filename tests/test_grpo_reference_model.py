# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise reference-model loading without model downloads or GPU dependencies."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class PolicyModel:
    config = SimpleNamespace(_attn_implementation="sdpa", _commit_hash="model-revision")

    def parameters(self):
        return iter([SimpleNamespace(dtype="policy-dtype")])

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        return cls()


class ReferenceModelTrustTests(unittest.TestCase):
    def setUp(self):
        # Replace only external libraries; import and execute the real trainer.
        names = (
            "torch",
            "torch.distributed",
            "torch.distributed.fsdp",
            "accelerate",
            "accelerate.utils",
            "transformers",
            "trl",
            "trl.data_utils",
            "trl.extras",
            "trl.extras.profiling",
            "trl.models",
            "trl.trainer",
            "trl.trainer.grpo_trainer",
            "trl.trainer.utils",
        )
        modules = {name: MagicMock() for name in names}
        self.factory = modules["trl.trainer.grpo_trainer"]
        modules["trl.trainer"].grpo_trainer = self.factory
        modules["accelerate.utils"].is_peft_model.return_value = False
        modules["torch"].Tensor = type("Tensor", (), {})
        modules["trl.extras.profiling"].profiling_decorator = lambda func: func
        factory = self.factory

        class BaseTrainer:
            def __init__(self, *, model, args):
                self.ref_model = None
                if args.beta != 0:
                    self.ref_model = factory.create_model_from_path(
                        "model-id", **args.model_init_kwargs
                    )
                self.generation_config = SimpleNamespace(suppress_tokens=None)
                token_ids = iter(range(5))
                self.processing_class = SimpleNamespace(
                    tokenizer=SimpleNamespace(
                        convert_tokens_to_ids=lambda token: next(token_ids)
                    )
                )
                self.accelerator = SimpleNamespace(is_main_process=False)

        modules["trl"].GRPOTrainer = BaseTrainer
        spec = importlib.util.spec_from_file_location(
            "reference_model_test_trainer",
            Path(__file__).resolve().parents[1] / "train" / "vlm_grpo_trainer.py",
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
        self.trainer = module.VLM3D_GRPOTrainer
        self.original_factory = self.factory.create_model_from_path

    def create_trainer(self, *, beta=0.1, model_kwargs=None, **kwargs):
        return self.trainer(
            model=PolicyModel(),
            args=SimpleNamespace(beta=beta, model_init_kwargs=model_kwargs or {}),
            **kwargs,
        )

    def test_reference_model_respects_explicit_and_default_permission(self):
        for kwargs, expected in (
            ({}, False),
            ({"trust_remote_code": False}, False),
            ({"trust_remote_code": True}, True),
        ):
            with (
                self.subTest(kwargs=kwargs),
                patch.object(
                    PolicyModel, "from_pretrained", return_value=PolicyModel()
                ) as load,
            ):
                self.create_trainer(**kwargs)
                self.assertIs(load.call_args.kwargs["trust_remote_code"], expected)
                self.assertEqual(load.call_args.args, ("model-id",))
                self.assertEqual(load.call_args.kwargs["revision"], "model-revision")
                self.assertEqual(load.call_args.kwargs["dtype"], "policy-dtype")
                self.assertEqual(load.call_args.kwargs["attn_implementation"], "sdpa")
                self.assertIs(
                    self.factory.create_model_from_path, self.original_factory
                )

    def test_model_init_kwargs_cannot_override_operator_permission(self):
        for permission in (False, True):
            with (
                self.subTest(permission=permission),
                patch.object(
                    PolicyModel, "from_pretrained", return_value=PolicyModel()
                ) as load,
            ):
                self.create_trainer(
                    trust_remote_code=permission,
                    model_kwargs={"trust_remote_code": not permission},
                )
                self.assertIs(load.call_args.kwargs["trust_remote_code"], permission)

    def test_factory_is_restored_when_reference_loading_fails(self):
        with (
            patch.object(
                PolicyModel, "from_pretrained", side_effect=RuntimeError("load failed")
            ),
            self.assertRaisesRegex(RuntimeError, "load failed"),
        ):
            self.create_trainer()
        self.assertIs(self.factory.create_model_from_path, self.original_factory)

    def test_zero_beta_does_not_load_a_reference_model(self):
        with patch.object(PolicyModel, "from_pretrained") as load:
            self.create_trainer(beta=0)
        load.assert_not_called()
        self.original_factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
