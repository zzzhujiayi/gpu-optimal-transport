"""Works with pytest or the standard-library unittest runner."""
import unittest
import numpy as np
from src.utils import generate_points, pairwise_squared_distances
from src.sinkhorn_cpu import sinkhorn_cpu
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from src.sinkhorn_gpu import sinkhorn_gpu
    from src.distance import pairwise_distance


class CPUChecks(unittest.TestCase):
    def check_plan(self, P, a, b, atol=1e-8):
        self.assertTrue(np.isfinite(P).all())
        self.assertTrue((P >= 0).all())
        np.testing.assert_allclose(P.sum(axis=1), a, atol=atol, rtol=0)
        np.testing.assert_allclose(P.sum(axis=0), b, atol=atol, rtol=0)
        self.assertAlmostEqual(float(P.sum()), 1, places=7)

    def test_cpu_sinkhorn(self):
        x, y, a, b = generate_points(64)
        P, info = sinkhorn_cpu(x, y, a, b, max_iter=2000, tol=1e-10)
        self.check_plan(P, a, b)
        self.assertTrue(info["converged"])
        self.assertLessEqual(info["marginal_error"], 1e-10)

    def test_zero_cost_known_solution(self):
        a, b = np.array([.2, .8]), np.array([.1, .3, .6])
        P, _ = sinkhorn_cpu(np.zeros((2, 2)), np.zeros((3, 2)), a, b)
        np.testing.assert_allclose(P, np.outer(a, b), atol=1e-12)

    def test_rectangular_nonuniform(self):
        rng = np.random.default_rng(7)
        x, y = rng.random((17, 3)), rng.random((23, 3))
        a, b = rng.random(17), rng.random(23)
        a /= a.sum()
        b /= b.sum()
        P, info = sinkhorn_cpu(x, y, a, b, max_iter=2000, tol=1e-10)
        self.check_plan(P, a, b)
        self.assertTrue(info["converged"])

    def test_small_regularization(self):
        x, y, a, b = generate_points(12)
        P, info = sinkhorn_cpu(x, y, a, b, reg=.005, max_iter=10000, tol=1e-9)
        self.check_plan(P, a, b)
        self.assertTrue(info["converged"])

    def test_iteration_limit_reported(self):
        P, info = sinkhorn_cpu(*generate_points(32), max_iter=1, tol=1e-15)
        self.assertEqual(info["iterations"], 1)
        self.assertFalse(info["converged"])
        self.assertTrue(np.isfinite(P).all())

    def test_invalid_parameters(self):
        for params in [dict(reg=0), dict(tol=0), dict(max_iter=0), dict(check_every=0)]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                sinkhorn_cpu(*generate_points(4), **params)
        x, y, a, b = generate_points(4)
        a[0] = 0
        with self.assertRaises(ValueError):
            sinkhorn_cpu(x, y, a, b)


@unittest.skipIf(torch is None, "PyTorch not installed")
class TorchChecks(unittest.TestCase):
    def test_cpu_and_torch_agreement(self):
        inputs = generate_points(64)
        P, _ = sinkhorn_cpu(*inputs, tol=1e-10, max_iter=2000)
        Q, info = sinkhorn_gpu(*inputs, device="cpu", tol=1e-10, max_iter=2000)
        np.testing.assert_allclose(P, Q, atol=1e-9, rtol=1e-6)
        self.assertTrue(info["converged"])

    def test_cpu_rejects_custom_kernel(self):
        with self.assertRaises(ValueError):
            sinkhorn_gpu(*generate_points(4), device="cpu", backend="naive")


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA GPU unavailable")
class CUDAChecks(unittest.TestCase):
    def test_distance_boundaries(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        rng = np.random.default_rng(14)
        for dtype in [np.float32, np.float64]:
            for n, m, dim in [(1, 1, 1), (17, 23, 2), (31, 19, 33), (32, 48, 16)]:
                x, y = rng.random((n, dim)).astype(dtype), rng.random((m, dim)).astype(dtype)
                expected = ((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=2)
                for backend in ["torch", "naive", "tiled"]:
                    with self.subTest(dtype=dtype, shape=(n, m, dim), backend=backend):
                        out = pairwise_distance(torch.as_tensor(x, device="cuda"),
                                                torch.as_tensor(y, device="cuda"), backend).cpu().numpy()
                        np.testing.assert_allclose(out, expected,
                                                   atol=2e-5 if dtype == np.float32 else 1e-12, rtol=2e-5)

    def test_full_solver_all_backends(self):
        rng = np.random.default_rng(19)
        x, y = rng.random((17, 3)), rng.random((23, 3))
        a, b = rng.random(17), rng.random(23)
        a /= a.sum()
        b /= b.sum()
        inputs = x, y, a, b
        for dtype in [np.float32, np.float64]:
            tol = 1e-7 if dtype == np.float32 else 1e-10
            cpu, cpu_info = sinkhorn_cpu(*inputs, dtype=dtype, tol=tol, max_iter=2000)
            for backend in ["torch", "naive", "tiled"]:
                with self.subTest(dtype=dtype, backend=backend):
                    gpu, info = sinkhorn_gpu(*inputs, backend=backend, dtype=torch.float32 if dtype == np.float32 else torch.float64,
                                             tol=tol, max_iter=2000)
                    self.assertTrue(info["converged"])
                    np.testing.assert_allclose(gpu.sum(1), a, atol=2 * tol, rtol=0)
                    np.testing.assert_allclose(gpu.sum(0), b, atol=2 * tol, rtol=0)
                    np.testing.assert_allclose(gpu, cpu, atol=2 * tol, rtol=1e-4)
                    self.assertAlmostEqual(info["transport_cost"], cpu_info["transport_cost"],
                                           places=5 if dtype == np.float32 else 8)

    def test_nondefault_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = torch.rand((17, 5), device="cuda", dtype=torch.float64)
            y = torch.rand((23, 5), device="cuda", dtype=torch.float64)
            reference = ((x[:, None] - y[None]) ** 2).sum(2)
            results = [pairwise_distance(x, y, backend) for backend in ["naive", "tiled"]]
        stream.synchronize()
        for out in results:
            torch.testing.assert_close(out, reference)


if __name__ == "__main__":
    unittest.main()
