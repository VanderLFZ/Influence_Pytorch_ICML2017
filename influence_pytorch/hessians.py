import torch


def hessian_vector_product(loss, params, v):

    grads = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)

    grad_vector_product = 0
    for g, vi in zip(grads, v):
        grad_vector_product += torch.sum(g * vi)

    hvp = torch.autograd.grad(grad_vector_product, params, retain_graph=True)

    return hvp


def flatten_params(params):
    return torch.cat([p.reshape(-1) for p in params])


def unflatten_params(flat_params, template_params):
    tensors = []
    offset = 0
    for param in template_params:
        numel = param.numel()
        tensors.append(flat_params[offset:offset+numel].view_as(param))
        offset += numel
    return tensors
