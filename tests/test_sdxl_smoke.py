import math, sys, unittest
from pathlib import Path
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sdxl_smoke as s  # noqa: E402


class GroupReportTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = nn.Module()
        self.model.lora_A = nn.ModuleDict({"identity": nn.Linear(2, 2, bias=False), "brand": nn.Linear(2, 2, bias=False)})
        self.named = list(self.model.named_parameters())
        self.preds = {t: s.predicate_for(t) for t in ("identity", "brand")}

    def test_only_the_term_that_backpropagates_gets_gradient(self):
        loss = self.model.lora_A["identity"](torch.ones(1, 2)).sum()
        loss.backward()
        report = s.group_report(self.named, self.preds)
        self.assertEqual(report["identity"]["status"], "ok")
        self.assertEqual(report["brand"]["status"], "no_grad")

    def test_nonfinite_gradient_fails(self):
        p = dict(self.named)["lora_A.identity.weight"]
        p.grad = torch.full_like(p, float("nan"))
        report = s.group_report(self.named, {"identity": s.predicate_for("identity")})
        self.assertEqual(report["identity"]["status"], "fail")
        self.assertFalse(report["identity"]["finite"])

    def test_x0_from_eps_inverts_forward_noising(self):
        x0 = torch.randn(3)
        eps = torch.randn(3)
        abar = 0.37
        x_t = math.sqrt(abar) * x0 + math.sqrt(1 - abar) * eps
        self.assertTrue(torch.allclose(s.x0_from_eps(x_t, eps, abar), x0, atol=1e-5))

    def test_cosine_term_zero_for_equal_features(self):
        f = torch.randn(4, 8)
        self.assertAlmostEqual(float(s.cosine_term(f, f)), 0.0, places=6)

    def test_preview_shape(self):
        out = s.preview_for_encoder(torch.zeros(1, 3, 512, 512))
        self.assertEqual(tuple(out.shape), (1, 3, s.CLIP_INPUT, s.CLIP_INPUT))

    def test_gpu_path_refuses_without_cuda(self):
        if torch.cuda.is_available():
            self.skipTest("CUDA present")
        with self.assertRaises(SystemExit):
            s.run(type("A", (), {"model": "x", "clip_model": "y", "image": Path("z"), "resolution": 64,
                                 "rank": 1, "seed": 0, "prompt": "p"})())


if __name__ == "__main__":
    unittest.main()
