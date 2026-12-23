import jax
import jax.numpy as jnp
from gradbench import wrap
from jax import grad


def to_tensor(x):
    return jnp.array(x, dtype=jnp.float32)


@wrap.function(pre=to_tensor, post=lambda x: x.item(), sync=jax.block_until_ready)
def square(x):
    return x * x


@wrap.function(pre=to_tensor, post=lambda x: x.item(), sync=jax.block_until_ready)
def double(x):
    gradient = grad(square)
    return gradient(x)
