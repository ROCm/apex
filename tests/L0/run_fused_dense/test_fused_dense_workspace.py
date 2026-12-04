import unittest

import torch
from apex import fused_dense


class FusedDenseHipblasltWorkspaceTest(unittest.TestCase):
    """FusedDense on the hipBLASLt path under different PyTorch hipBLASLt workspace limits."""

    def setUp(self):
        self.prev_blas_library = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library("hipblaslt")
        if torch.backends.cuda.preferred_blas_library() != torch._C._BlasBackend.Cublaslt:
            torch.backends.cuda.preferred_blas_library(self.prev_blas_library)
            self.skipTest("hipBLASLt is not supported on this GPU")
        self.prev_workspace_size = torch.backends.cuda.cublaslt_workspace_size()

    def tearDown(self):
        torch.backends.cuda.cublaslt_workspace_size(self.prev_workspace_size)
        torch.backends.cuda.preferred_blas_library(self.prev_blas_library)

    def _check(self, batch, in_features, out_features):
        torch.manual_seed(0)
        dense = fused_dense.FusedDense(in_features, out_features).cuda()
        x = torch.randn(batch, in_features, device="cuda", requires_grad=True)
        dy = torch.randn(batch, out_features, device="cuda") / batch**0.5
        y = dense(x)
        y.backward(dy)

        X, W, B, DY = (t.detach().double().cpu() for t in (x, dense.weight, dense.bias, dy))
        for name, got, ref in (
            ("output", y, X @ W.t() + B),
            ("grad_input", x.grad, DY @ W),
            ("grad_weight", dense.weight.grad, DY.t() @ X),
            ("grad_bias", dense.bias.grad, DY.sum(0)),
        ):
            torch.testing.assert_close(got.detach().double().cpu(), ref, atol=1e-4, rtol=1e-4, msg=lambda m: f"{name}: {m}")

    def test_workspace_limits(self):
        # Large-batch, small-feature shapes are where hipBLASLt prefers kernels that need a workspace.
        for size in (0, 4 * 1024 * 1024, self.prev_workspace_size):
            torch.backends.cuda.cublaslt_workspace_size(size)
            for stream in (torch.cuda.current_stream(), torch.cuda.Stream()):
                with self.subTest(workspace_size=size, stream=stream), torch.cuda.stream(stream):
                    self._check(8192, 128, 256)
                    self._check(64, 1024, 3072)
