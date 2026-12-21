import importlib.util
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


@unittest.skipUnless(importlib.util.find_spec("torch") and Path(".cache/metrics/pycocotools").exists(),
                     "Use GPU Python and local project dependencies")
class Transport(unittest.TestCase):
    def test_strict(self):
        import torch
        from kaho_tta import check_state
        a = {"a":torch.ones(2)}
        for b in ({},{**a,"b":a["a"]},{"a":torch.ones(3)},{"a":a["a"].double()},
                  {"a":torch.zeros(2)},{"a":torch.full((2,),float("nan"))}):
            with self.assertRaises(ValueError):
                check_state(a,b,True)

    def test_payload(self):
        from kaho_tta import root,decode_payload
        b = (root/"adapter_1729_24.kaho").read_bytes()
        p = decode_payload(b)
        self.assertEqual(len(p["adapters"]),12)
        for corrupt in (b[:-1],b+b"0",b[:50]+bytes([b[50]^1])+b[51:]):
            with self.assertRaises(ValueError):
                decode_payload(corrupt)

    def test_kl(self):
        import torch
        from kaho_tta import quadratic
        cov = torch.tensor([[2.,.4],[.4,1.]],dtype=torch.float64)
        delta = torch.tensor([.1,-.4],dtype=torch.float64)
        normal = torch.distributions.MultivariateNormal
        expected = torch.distributions.kl_divergence(normal(delta,cov),normal(delta*0,cov))
        torch.testing.assert_close(quadratic(delta,torch.linalg.inv(cov)),expected)
