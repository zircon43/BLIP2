"""Bridge architectures with explicit parameter counts and orthogonal factors."""
import torch
from torch import nn


class LinearBridge(nn.Linear):
    pass


class GELUBridge(nn.Module):
    def __init__(self, d_in, d_out, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(d_in, width), nn.GELU(), nn.Linear(width, d_out))

    def forward(self, x):
        return self.layers(x)


class GLUBridge(nn.Module):
    """Classical sigmoid GLU: W_out((W_value x) * sigmoid(W_gate x))."""
    def __init__(self, d_in, d_out, width):
        super().__init__()
        self.input = nn.Linear(d_in, 2 * width)
        self.output = nn.Linear(width, d_out)

    def forward(self, x):
        value, gate = self.input(x).chunk(2, dim=-1)
        return self.output(value * torch.sigmoid(gate))


class OrthogonalBridge(nn.Module):
    """U diag(s) V^T x + b; U,V have orthonormal columns.

    Low rank is not an isometry of the entire input space. Singular values must
    be retained to approximate an arbitrary pretrained linear map. Analytically
    fitted factors are stored as parameters with gradients disabled, and count
    toward deployed parameter storage exactly like the other architectures.
    """
    def __init__(self, u, singular, v, bias):
        super().__init__()
        if u.shape[1] != len(singular) or v.shape[1] != len(singular):
            raise ValueError("Inconsistent factor shapes")
        for name, value in (("u", u), ("singular", singular), ("v", v), ("bias", bias)):
            self.register_parameter(name, nn.Parameter(value.detach().contiguous(), requires_grad=False))

    def forward(self, x):
        return ((x @ self.v) * self.singular) @ self.u.T + self.bias

    def dense_weight(self):
        return (self.u * self.singular) @ self.v.T

    def orthogonality_error(self):
        eye = torch.eye(len(self.singular), device=self.u.device, dtype=self.u.dtype)
        return max((self.u.T @ self.u - eye).abs().max().item(),
                   (self.v.T @ self.v - eye).abs().max().item())


def parameter_count(model):
    """All deployed scalar parameters, including frozen analytic factors."""
    return sum(p.numel() for p in model.parameters())


def stable_svd(matrix):
    """Use FP64 QR-based CUDA SVD; default FP32 Jacobi loses orthogonality here."""
    kwargs = {"driver": "gesvd"} if matrix.is_cuda else {}
    u, s, vh = torch.linalg.svd(matrix.double(), full_matrices=False, **kwargs)
    return u.to(matrix.dtype), s.to(matrix.dtype), vh.to(matrix.dtype)


@torch.no_grad()
def weight_svd_bridges(weight, bias, ranks):
    u, s, vh = stable_svd(weight)
    return {r: OrthogonalBridge(u[:, :r].clone(), s[:r].clone(), vh[:r].T.clone(), bias.clone()) for r in ranks}


@torch.no_grad()
def calibrated_bridges(weight, bias, x_train, ranks):
    """Training-distribution-aware reduced-rank approximation of frozen W.

    Minimize ||(X-mean(X))(W-Wr)^T||_F under rank(Wr)<=r.
    SVD(W C^1/2), followed by C^-1/2, solves this on the retained covariance
    support. A compact SVD re-expresses each result with orthonormal U,V.
    Only training inputs and the pretrained teacher are used.
    """
    mean_x = x_train.mean(dim=0)
    xc = x_train - mean_x
    covariance = xc.T @ xc / len(xc)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance.double())
    cutoff = eigenvalues.max() * 1e-8
    keep = eigenvalues > cutoff
    ev = eigenvalues[keep].float()
    basis = eigenvectors[:, keep].float()
    root = basis * ev.sqrt()
    inverse = (basis / ev.sqrt()).T
    a, singular, vh = stable_svd(weight @ root)
    models = {}
    for rank in ranks:
        used = min(rank, len(singular))
        # QR + small SVD avoids a separate 2560x768 SVD for every rank.
        right = ((singular[:used, None] * vh[:used]) @ inverse).T
        q, r = torch.linalg.qr(right, mode="reduced")
        cu, cs, cvh = stable_svd(r.T)
        u = a[:, :used] @ cu
        v = q @ cvh.T
        wr = (u * cs) @ v.T
        corrected_bias = bias + (weight - wr) @ mean_x
        models[rank] = OrthogonalBridge(u, cs, v, corrected_bias)
    return models, {"covariance_supported_rank": int(keep.sum()), "covariance_cutoff": cutoff.item()}


@torch.no_grad()
def fit_ridge(x, y, regularization):
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x-mx, y-my
    covariance = xc.double().T @ xc.double() / len(xc)
    rhs = xc.double().T @ yc.double() / len(xc)
    penalty = regularization * covariance.diag().mean()
    coefficients = torch.linalg.solve(covariance + penalty * torch.eye(x.shape[1], device=x.device), rhs).float()
    model = LinearBridge(x.shape[1], y.shape[1], device=x.device)
    model.weight.copy_(coefficients.T)
    model.bias.copy_(my-mx @ coefficients)
    return model.requires_grad_(False).eval()
