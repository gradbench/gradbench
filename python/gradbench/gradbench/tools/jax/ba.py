import jax
import jax.numpy as jnp
import numpy as np
from gradbench import wrap
from gradbench.adbench.defs import BA_NCAMPARAMS
from gradbench.tools.jax.ba_objective import compute_reproj_err, compute_w_err

jax.config.update("jax_enable_x64", True)


def _reproj_from_params(params, feat):
    return compute_reproj_err(
        params[:BA_NCAMPARAMS],
        params[BA_NCAMPARAMS : BA_NCAMPARAMS + 3],
        params[BA_NCAMPARAMS + 3],
        feat,
    )


@jax.jit
def ba_objective(cams, X, w, feats, obs):
    reproj_err = jax.vmap(compute_reproj_err)(cams[obs[:, 0]], X[obs[:, 1]], w, feats)
    return reproj_err, jax.vmap(compute_w_err)(w)


@jax.jit
def ba_jacobian(cams, X, w, feats, obs):
    """Compute the sparse Jacobian in compressed sparse row format."""
    n, m, p = cams.shape[0], X.shape[0], w.shape[0]
    cam_idx, pt_idx = obs[:, 0], obs[:, 1]

    # Each reprojection error depends on one camera, one 3D point, and one
    # weight, so its Jacobian is a dense 2x15 block per observation.
    params = jnp.concatenate([cams[cam_idx], X[pt_idx], w[:, None]], axis=1)
    reproj_jac = jax.vmap(jax.jacrev(_reproj_from_params))(params, feats)

    # Each weight error depends only on the corresponding weight.
    w_jac = jax.vmap(jax.grad(compute_w_err))(w)

    block_size = BA_NCAMPARAMS + 3 + 1
    w_col = BA_NCAMPARAMS * n + 3 * m + jnp.arange(p, dtype=jnp.int32)
    block_cols = jnp.concatenate(
        [
            BA_NCAMPARAMS * cam_idx[:, None]
            + jnp.arange(BA_NCAMPARAMS, dtype=jnp.int32),
            BA_NCAMPARAMS * n + 3 * pt_idx[:, None] + jnp.arange(3, dtype=jnp.int32),
            w_col[:, None],
        ],
        axis=1,
    )
    # Both rows of a block have the same columns.
    block_cols = jnp.repeat(block_cols, 2, axis=0)

    rows = jnp.concatenate(
        [
            block_size * jnp.arange(2 * p + 1, dtype=jnp.int32),
            2 * block_size * p + jnp.arange(1, p + 1, dtype=jnp.int32),
        ]
    )
    cols = jnp.concatenate([block_cols.reshape(-1), w_col])
    vals = jnp.concatenate([reproj_jac.reshape(-1), w_jac])
    return rows, cols, vals


def prepare(input):
    n, m, p = input["n"], input["m"], input["p"]
    cams = jnp.array(np.tile(input["cam"], (n, 1)), dtype=jnp.float64)
    X = jnp.array(np.tile(input["x"], (m, 1)), dtype=jnp.float64)
    w = jnp.array(np.full(p, input["w"], dtype=np.float64))
    feats = jnp.array(np.tile(input["feat"], (p, 1)), dtype=jnp.float64)
    obs = jnp.array(
        np.stack(
            [np.arange(p, dtype=np.int32) % n, np.arange(p, dtype=np.int32) % m], 1
        )
    )
    return cams, X, w, feats, obs


def objective_output(errors):
    reproj_err, w_err = errors
    return {
        "reproj_error": {
            "elements": reproj_err[0].tolist(),
            "repeated": int(reproj_err.shape[0]),
        },
        "w_err": {"element": float(w_err[0]), "repeated": int(w_err.shape[0])},
    }


def jacobian_output(jacobian):
    def dedup(a):
        return jnp.concatenate([a[:30], a[-1:]]).tolist()

    rows, cols, vals = jacobian
    return {"rows": dedup(rows), "cols": dedup(cols), "vals": dedup(vals)}


@wrap.multiple_runs(pre=prepare, post=objective_output, sync=jax.block_until_ready)
def objective(input):
    return ba_objective(*input)


@wrap.multiple_runs(pre=prepare, post=jacobian_output, sync=jax.block_until_ready)
def jacobian(input):
    return ba_jacobian(*input)
