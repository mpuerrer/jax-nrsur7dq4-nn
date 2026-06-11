# The spins t[0] → f_ref posterior remapping

This document derives the equations behind `examples/remap_posterior_t0_to_fref.py` and `src/jax_nrsur7dq4_nn/forward_remap.py`. The aim is to make the geometry and the LAL conventions explicit, so anyone reading the code can see why each rotation, each angle, and each phase shift is needed.

The reader is assumed to know what a quasi-circular precessing binary looks like at the schematic level (orbital plane, spin vectors, inclination, ascending node) but **no** familiarity with the NRSur7dq4 code, gwsurrogate internals, or the LAL precessing-spin conventions is required.

## 1 Setting and notation

A precessing-binary waveform depends on intrinsic parameters $(m_1, m_2, \vec\chi_1, \vec\chi_2)$ and extrinsic parameters $(d_L,\,\theta_{JN},\,\phi_{JL},\,\psi,\,t_c,\,\alpha,\,\delta,\,\phi_{\rm ref})$. Spin vectors are dimensionless: $\vec\chi_i \equiv \vec S_i/m_i^2$, $|\vec\chi_i|\le 1$. We set $G=c=1$ throughout and write times in units of the total mass $M=m_1+m_2$ where convenient. The unit-vector $\hat L$ is along the orbital angular momentum, $\hat n = (\vec r_1-\vec r_2)/|\vec r_1-\vec r_2|$ is the binary separation direction, and $\hat N$ is the unit vector from the source to the observer (line of sight).

**Time anchors.** Two time slices appear in this work:

- `t[0]`: the start of the NRSur7dq4 (and NRSur7dq4NN) native time grid, $t \approx -4300\,M$ before merger. This is where the JAX surrogate was trained to ingest spins.
- `t_ref`: the time at which the orbital angular frequency $\omega_{\rm orb}$ first reaches a target value $\omega_{\rm ref}$, fixed by an external $f_{\rm ref}$:
  $$
    \omega_{\rm ref} \;=\; \pi\, f_{\rm ref}\, M_{\rm sec},
    \qquad
    M_{\rm sec} \;=\; M\cdot T_\odot,
    \quad T_\odot \approx 4.9255\times 10^{-6}\,\text{s}.
  $$
  For $f_{\rm ref}=20\,$Hz on a $87.5\,M_\odot$ system, $t_{\rm ref} \approx -10^3\,M$ (later than `t[0]`).

We write $\omega(t)$ for the orbital angular frequency along the inspiral, and $\Phi(t)$ for the orbital phase, $\Phi'(t)=\omega(t)$. $\Phi$ is integrated from `t[0]` with the convention $\Phi(t[0])=0$.

**Two posteriors.** A bilby PE run with `spin_convention: t0` samples $(\theta_{JN},\phi_{JL},\theta_1,\theta_2,\phi_{12},a_1,a_2,\phi_{\rm ref})$ **at `t[0]`**: the spins fed to the surrogate are interpreted as spins-at-`t[0]`. The same parameter names, with `spin_convention: fref`, would mean spins-at-`t_ref`. The posterior columns are identical; only the meaning of the spin angles differs. Forward-remap converts a t[0]-flavoured posterior to an f_ref-flavoured one without re-sampling.

## 2 The LAL source frame and the forward transform

### 2.1 What `XLALSimInspiralTransformPrecessingNewInitialConditions` does

The forward transform (called by bilby's `bilby_to_lalsimulation_spins`) consumes the seven angles $(\theta_{JN},\phi_{JL},\theta_1,\theta_2,\phi_{12},a_1,a_2)$ plus $(m_1,m_2,f_{\rm ref},\phi_{\rm ref})$ and returns Cartesian spin components $(s_{1x},s_{1y},s_{1z},s_{2x},s_{2y},s_{2z})$ together with the inclination $\iota \equiv \angle(\hat L, \hat N)$. The output spins live in the **LAL source frame**:

$$
\hat L = \hat z, \qquad
\hat n = \hat x \cos\phi_{\rm ref} + \hat y \sin\phi_{\rm ref}.
$$

The frame is anchored at the time slice corresponding to $f_{\rm ref}$ (i.e. `t_ref`). Reading the source code path inside LAL (`lalsimulation/lib/LALSimInspiral.c`, `XLALSimInspiralTransformPrecessingNewInitialConditions`):

1. Start in a working frame with $\hat L_N = \hat z$. Place $\hat s_1$ at zenith $\theta_1$ and azimuth $\phi_{\rm ref}$ (this is what makes `phi_ref` show up in the output azimuths). Place $\hat s_2$ at zenith $\theta_2$ and azimuth $\phi_{12}+\phi_{\rm ref}$.
2. Form the magnitudes $\vec s_i = m_i^2\, a_i\, \hat s_i$ (note the $m_i^2$, not $m_i$ — it gives angular momenta, not dimensionless spins).
3. Compute the orbital angular momentum magnitude including the 2 PN correction:
   $$
     L \;=\; L_{\rm Newt}\Bigl(1 + v_0^2\, L_{2{\rm PN}}(\eta)\Bigr),
     \quad
     L_{\rm Newt} = \frac{M^2 \eta}{v_0},
     \quad
     v_0 = (\pi M_{\rm sec} f_{\rm ref})^{1/3},
   $$
   with $\eta = m_1 m_2/M^2$ and $L_{2{\rm PN}}(\eta) = \tfrac{3}{2}+\eta/6$.
4. Form $\vec J = \vec L + \vec s_1 + \vec s_2$, normalise to $\hat J$, write $\hat J = (\sin\theta_0\cos\phi_0, \sin\theta_0\sin\phi_0, \cos\theta_0)$.
5. Apply three rigid rotations that put $\hat J$ along $\hat z$ and $\hat L_N$ at azimuth $\phi_{JL}$ around the new $\hat z$. The line of sight is then placed in the $y$–$z$ plane:
   $$
     \hat N = (0,\;\sin\theta_{JN},\;\cos\theta_{JN}).
   $$
6. Rotate back so $\hat L_N = \hat z$ and the spin frame is the final "LAL source frame at $f_{\rm ref}$": this rotation includes a final $\mathrm{R}_z\bigl(\pi/2 - \phi_N - \phi_{\rm ref}\bigr)$ that fixes the azimuth of $\hat n$ to $\phi_{\rm ref}$.

Step 6 also rotates $\hat N$ along with the spins, and the explicit azimuth ends up at $\pi/2 - \phi_{\rm ref}$ of $\hat n$. The clean final-form expression is:

$$
\boxed{\;
  \hat N \;=\; \bigl(\sin\iota\,\sin\phi_{\rm ref},\;
                     \sin\iota\,\cos\phi_{\rm ref},\;
                     \cos\iota\bigr)
\;}
\qquad\text{(LAL source frame).}
$$

This is **the** equation that the inverse LAL function relies on, and the one the original t[0]→f_ref remap implicitly broke.

### 2.2 The inverse: `XLALSimInspiralTransformPrecessingWvf2PE`

The inverse is given $(\iota,\, \vec s_1,\, \vec s_2,\, m_1,\, m_2,\, f_{\rm ref},\, \phi_{\rm ref})$ — assumed to live in the LAL source frame at $f_{\rm ref}$, which is to say: $\hat L = \hat z$ in the input frame, the spin components define $\theta_i = \arccos(s_{iz}/a_i)$ and $\phi_{12}=\phi_2-\phi_1$ with $\phi_i=\arctan2(s_{iy},s_{ix})$, $\hat N$ is consistent with the displayed equation.

Pseudocode inside `XLALSimInspiralTransformPrecessingWvf2PE`:

```python
chi_i  = |s_i|;  hat_si = s_i / chi_i
theta_i = arccos(hat_si.z);   phi_i = atan2(hat_si.y, hat_si.x)
phi_12 = phi_2 - phi_1
L      = L_PN(M, eta, v(f_ref))                  # same 2 PN expression
vec_J  = L*z_hat + m1**2*s1 + m2**2*s2
hat_J  = vec_J / |vec_J|
N_hat  = (sin(iota)*sin(phi_ref), sin(iota)*cos(phi_ref), cos(iota))
theta_jn = arccos(hat_J . N_hat)
# rotate to put hat_J along z and hat_N in y–z plane;
# read phi_jl off the rotated L̂.
```

The crucial observation: the inverse reads $\theta_{JN}$ as the angle between $\hat J$ (formed from input spins + $L$) and the $\hat N$ constructed from the input $(\iota, \phi_{\rm ref})$. **All four inputs $(\iota, s_1, s_2, \phi_{\rm ref})$ must be coherent at the same instant** for the answer to be physical.

### 2.3 Round-trip

The forward and inverse transforms are exact inverses: calling forward with $(\theta_{JN},\phi_{JL},\theta_i,\phi_{12},a_i)$ and then inverse on the returned $(\iota, \vec s_i)$ recovers all input angles to floating-point precision. We have verified this on random configurations to better than $10^{-15}\,\text{rad}$ — provided the same $(m_1,m_2,f_{\rm ref},\phi_{\rm ref})$ are used in both calls.

## 3 The two surrogate frames

The NN and gwsurrogate dynamics produce trajectories in two related but distinct rotating frames.

### 3.1 The inertial-at-`t[0]` frame

This is the frame the NN ingests spins in. By default `init_quat = I` and `init_orbphase = 0`, so at $t = t[0]$:

- $\hat L(t[0]) = \hat z$,
- $\hat n(t[0]) = \hat x$, i.e. $\Phi(t[0])=0$,
- the bilby-input spins $(\vec\chi_1^{\,t[0]}, \vec\chi_2^{\,t[0]})$ are the Cartesian components in this frame.

At later times, $\hat L(t)$ tilts and precesses around $\hat J$, but the frame axes themselves do **not** rotate — they remain the $\hat x, \hat y, \hat z$ basis fixed at $t[0]$. The dynamics trajectories $\vec\chi_i(t)$ are reported in this frame for the NN backend.

### 3.2 The coprecessing frame at `t`

The coprecessing frame at time $t$ is defined so that at every instant:

- $\hat z_{\rm copr}(t) = \hat L(t)$,
- $\hat x_{\rm copr}(t)$ tracks the **non-orbital** part of the coprecessing rotation, fixed by minimising the rate of change of the Wigner-D matrices (gwsurrogate's choice).

Crucially: at $t=t[0]$ with $\Phi(t[0])=0$ and $\hat L(t[0])=\hat z$, the coprecessing frame *coincides* with the inertial frame **and** with $\hat n(t[0])=\hat x$. But at later $t$, even though $\hat L = \hat z_{\rm copr}$ identically, the coprecessing $\hat x_{\rm copr}$ does **not** track $\hat n(t)$: $\hat n(t)$ rotates by an extra $\Phi(t)$ about $\hat z_{\rm copr}$. So:

$$
  \hat n(t) \;=\; \mathrm{R}_{\hat z_{\rm copr}}\!\bigl(\Phi(t)\bigr)\,\hat x_{\rm copr}.
$$

The unit quaternion $q(t) = (w,x,y,z)$ encodes the rotation that takes vectors **from** the coprecessing frame **to** the inertial frame:

$$
  \vec v_{\rm inertial} \;=\; R(q(t))\,\vec v_{\rm copr},
  \qquad
  R(q) = \begin{pmatrix}
    1-2(y^2+z^2) & 2(xy-zw) & 2(xz+yw)\\
    2(xy+zw) & 1-2(x^2+z^2) & 2(yz-xw)\\
    2(xz-yw) & 2(yz+xw) & 1-2(x^2+y^2)
  \end{pmatrix}.
$$

`init_quat = I` is the statement $q(t[0])=(1,0,0,0)$, identity, hence inertial = coprecessing at $t[0]$ as claimed.

### 3.3 The co-orbital frame and its relation to the coprecessing frame

The relation $\hat n(t) = \mathrm{R}_{\hat z_{\rm copr}}(\Phi(t))\,\hat x_{\rm copr}$ above is exactly the change of basis between two distinct rotating frames that both have $\hat z = \hat L(t)$:

- **Co-orbital frame at `t`** — a.k.a. the **LAL source frame at `t`**, the frame in which §2.1's forward LAL transform reports its output spins. Its axes are
  $$
    \hat z_{\rm coorb}(t) = \hat L(t), \qquad
    \hat x_{\rm coorb}(t) = \hat n(t), \qquad
    \hat y_{\rm coorb}(t) = \hat L(t) \times \hat n(t).
  $$
  This is the frame in which the LAL/bilby angle conventions are defined: $\theta_i = \arccos(\hat\chi_i\cdot\hat L)$, $\phi_i = \arctan_2(\hat\chi_i\cdot(\hat L\times\hat n),\,\hat\chi_i\cdot\hat n)$, and $\phi_{12}=\phi_2-\phi_1$.

- **Coprecessing frame at `t`** — the frame the NRSur7dq4 / gwsurrogate dynamics surrogate uses internally. Same $\hat z = \hat L(t)$, but $\hat x_{\rm copr}$ chosen to minimise the rate of change of the Wigner-D matrices that link it to the inertial frame.

The two frames share $\hat z$ but differ by a pure rotation about it whose angle grows as $\Phi(t)$:
$$
  \hat n(t) \;=\; \mathrm{R}_{\hat z_{\rm copr}}\!\bigl(\Phi(t)\bigr)\,\hat x_{\rm copr},
  \qquad
  \vec v_{\rm copr} \;=\; \mathrm{R}_{\hat z}\!\bigl(\Phi(t)\bigr)\,\vec v_{\rm coorb}.
$$

The three "$\hat L = \hat z$" frames in this work line up as:

| Frame | $\hat x$ axis | $\hat z$ axis | Rotates? |
|---|---|---|---|
| co-orbital (= LAL source frame at `t`) | $\hat n(t)$ | $\hat L(t)$ | yes, with $\hat L$ and $\hat n$ |
| coprecessing | $\hat x_{\rm copr}(t)$ — minimal-rotation axis | $\hat L(t)$ | yes, with $\hat L$ only |
| inertial-at-`t[0]` | $\hat x$ fixed at `t[0]` (= $\hat n(t[0])$ when `init_orbphase=0`) | $\hat z$ fixed at `t[0]` (= $\hat L(t[0])$) | no |

The gwsurrogate `dyn_sur` docstring is explicit about all this:

> The above spins must be in the lalsimulation conventions, where $\chi_z = \vec\chi\cdot\hat L$, $\chi_x = \vec\chi\cdot\hat n$, $\chi_y = \vec\chi\cdot(\hat L\times\hat n)$. ... This is equivalent to specifying the spins in the coorbital frame used in the surrogate papers. The surrogate internally initializes the spins in the coprecessing frame. Therefore, before evaluating the surrogate, the spins will be rotated about the z-axis by `init_orbphase`.

So gwsurrogate ingests inputs in the co-orbital frame (= LAL source frame at the chosen reference time), converts to coprecessing internally via $\mathrm{R}_{\hat z}(\texttt{init\_orbphase})$, and returns trajectories in the coprecessing frame. With the default `init_orbphase=0` applied at `t[0]`, coorbital and coprecessing frames coincide at `t[0]` because $\Phi(t[0])=0$ — but they diverge at later $t$ by exactly $\mathrm{R}_{\hat z}(\Phi(t))$, which is what the remap pipeline must absorb when expressing spins-at-`t_ref` in a frame the LAL inverse can consume.

### 3.4 What each surrogate backend actually returns

`forward_remap_t0_to_fref_batch` (NN backend):

1. Evaluate the NN dynamics on $t_{\rm native}$. Get $\vec\chi_i^{\,\rm inertial}(t)$ and $q(t)$.
2. Find $t_{\rm ref}$ from $\omega(t_{\rm ref}) = \omega_{\rm ref}$ by linear interpolation in $\omega(t)$.
3. Interpolate $\vec\chi_i^{\,\rm inertial}(t_{\rm ref})$ and $q(t_{\rm ref})$.
4. Compute $\vec\chi_i^{\,\rm copr}(t_{\rm ref}) = R(q(t_{\rm ref}))^{-1}\,\vec\chi_i^{\,\rm inertial}(t_{\rm ref})$.

The returned spin components are in the coprecessing frame at `t_ref`. In particular $\hat L(t_{\rm ref}) = \hat z$ in the output frame.

`forward_remap_t0_to_fref_gwsur_batch` (gwsurrogate backend):

The gwsurrogate ODE call `dyn_sur(q, chiA0, chiB0)` already returns spin trajectories in the coprecessing frame, on the same time grid as the orbital phase. We interpolate at $t_{\rm ref}$ and read off $q(t_{\rm ref})$ from the output quaternion array.

**Both backends return spins in the same frame: coprecessing at `t_ref`.** A frequent footgun: this is **not** the LAL source frame at $f_{\rm ref}$, because that frame additionally enforces $\hat n(t_{\rm ref}) = \hat x_{\rm src}\cos\phi_{\rm ref} + \hat y_{\rm src}\sin\phi_{\rm ref}$, which fixes its azimuth. The two frames share $\hat z$ but their $\hat x$ axes differ by an azimuthal rotation. The next section shows that this azimuthal mismatch is exactly what is absorbed into a recomputed $\phi_{\rm ref}$.

## 4 The remap derivation

We now have everything needed to derive the remap formulas. Inputs:

- A bilby posterior sample at sampling frequency $f_{\rm samp}$ with the t[0] spin convention. From its angles $(\theta_{JN},\phi_{JL},\theta_i,\phi_{12},a_i,\phi_{\rm ref}^{(0)})$ we have, by `bilby_to_lalsimulation_spins`:
  - $\iota_{0} \equiv \iota$ as returned by the forward LAL call — the inclination at sampling frame, **interpreted by the user as inclination at `t[0]`**, so $\iota_0 = \angle(\hat L(t[0]),\hat N)$.
  - Cartesian spins $(\vec s_1^{\,t[0]}, \vec s_2^{\,t[0]})$ in the LAL source frame at sampling, which by construction is also the inertial-at-`t[0]` frame for the NN's purposes (since the bilby angles are interpreted at `t[0]`).
  - Orbital phase $\phi_{\rm ref}^{(0)}$.

- A target reference frequency $f_{\rm ref}^{\rm tgt}$.

We want a coherent posterior sample at $f_{\rm ref}^{\rm tgt}$ — a new $(\theta_{JN}',\phi_{JL}',\theta_i',\phi_{12}',a_i',\phi_{\rm ref}')$ — by composing forward-evolve, frame-change, then the LAL inverse. The key invariants are:

- $\hat N$ is the line of sight: a fixed direction in the sky, frame-independent.
- $|\vec\chi_i|$ is preserved by spin precession.
- $\theta_{JN}$ is conserved by spin precession ($\hat J$ is also preserved to a good approximation in the secular limit).

But $\iota \equiv \angle(\hat L,\hat N)$ is **not** conserved ($\hat L$ precesses around $\hat J$), and the orbital phase the LAL inverse needs is **not** $\phi_{\rm ref}^{(0)}$.

### 4.1 The line of sight in the inertial-at-`t[0]` frame

From §2.1, in the LAL source frame at sampling ($=$ inertial-at-`t[0]` for the t0 spin convention):

$$
  \hat N^{\rm inertial}
  \;=\; \bigl(\sin\iota_0\,\sin\phi_{\rm ref}^{(0)},\;
              \sin\iota_0\,\cos\phi_{\rm ref}^{(0)},\;
              \cos\iota_0\bigr).
$$

This vector is fixed forever — it is the source-to-observer direction in the simulation's inertial frame. Forward time evolution of the spins does not move it.

### 4.2 $\hat N$ in the coprecessing-at-`t_ref` frame

Both backends report spins in the coprecessing-at-`t_ref` frame. The frame-change matrix from inertial to coprecessing at `t_ref` is $R(q(t_{\rm ref}))^{-1} = R(q(t_{\rm ref}))^{\!\top}$ (rotation matrices are orthogonal):

$$
  \hat N^{\rm copr}
  \;=\; R\bigl(q(t_{\rm ref})\bigr)^{\!\top}\,\hat N^{\rm inertial}.
$$

In code (Python, single sample):

```python
q_ref = out["q_ref"][i]            # (4,) unit quaternion w,x,y,z
N_inertial = np.array([
    np.sin(iota_t0) * np.sin(phase_t0),
    np.sin(iota_t0) * np.cos(phase_t0),
    np.cos(iota_t0),
])
R = quat_R(q_ref)
N_coprec = R.T @ N_inertial
```

### 4.3 Reading off `iota_tref` and `phase_tref`

We want a $(\iota', \phi_{\rm ref}')$ pair such that the LAL inverse, applied to spins-at-`t_ref` in the coprecessing-at-`t_ref` frame, recovers physical $(\theta_{JN}',\phi_{JL}',\theta_i',\phi_{12}',a_i')$. By §2.1, the constraint is

$$
  \hat N^{\rm copr}
  \;=\; \bigl(\sin\iota'\,\sin\phi_{\rm ref}',\;
              \sin\iota'\,\cos\phi_{\rm ref}',\;
              \cos\iota'\bigr).
$$

The system is solved component-wise:

$$
  \boxed{\;
    \iota' \;=\; \arccos\bigl(\hat N^{\rm copr}_z\bigr),
    \qquad
    \phi_{\rm ref}'
    \;=\; \Bigl(\tfrac{\pi}{2}
                - \arctan_2\!\bigl(\hat N^{\rm copr}_y,\,\hat N^{\rm copr}_x\bigr)
          \Bigr) \bmod 2\pi.
  \;}
$$

The factor of $\pi/2$ encodes that $\hat N^{\rm copr} = (\sin\iota \sin\phi, \sin\iota\cos\phi, \cos\iota)$, not the more familiar spherical convention $(\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta)$ — its azimuth is $\pi/2 - \phi_{\rm ref}$. (The cosine on $\hat N^{\rm copr}_y$ and the sine on $\hat N^{\rm copr}_x$ in the LAL source-code convention swap the roles, and $\arctan_2$ inverts.)

### 4.4 Why the orbital phase changes

The new $\phi_{\rm ref}' = \phi_{\rm ref}^{\rm tref}$ is **not** the old $\phi_{\rm ref}^{(0)}$, even modulo $2\pi$. The reason is geometric: $\phi_{\rm ref}^{(0)}$ fixed $\hat n(t[0])$ relative to the inertial-frame $\hat N$; $\phi_{\rm ref}'$ has to fix $\hat N^{\rm copr}$ — i.e. $\hat N$ in the coprecessing-at-`t_ref` frame — relative to the azimuth of $\hat n(t_{\rm ref})$ in *that* frame. Two effects feed into the difference:

1. The orbital phase has advanced from $\Phi(t[0])=0$ to $\Phi(t_{\rm ref}) > 0$, so $\hat n$ has rotated by $\Phi(t_{\rm ref})$ in the coprecessing frame.
2. The coprecessing-frame $\hat x$-axis is **not** $\hat n(t_{\rm ref})$: it has rotated about $\hat L$ by a different angle than $\hat n$ has, because the coprecessing rotation tracks the non-orbital part of the precession dynamics.

The two effects combine into a single azimuthal offset that $\phi_{\rm ref}' = \pi/2 - \arctan_2(\hat N^{\rm copr}_y, \hat N^{\rm copr}_x)$ absorbs automatically. **This is why it is enough to compute $\phi_{\rm ref}'$ from $\hat N^{\rm copr}$ alone — neither $\Phi(t_{\rm ref})$ nor the coprecessing-vs-coorbital azimuth difference need be tracked separately.** The diagnostic `orbphase_at_tref_remap` is exposed but is not used in the formula; it is logged for users who want to cross-check the geometry.

### 4.5 The full remap pipeline (per posterior sample)

Putting steps 4.1–4.3 together:

1. **Sampling-frame Cartesian spins.** Apply forward LAL transform to the t[0] bilby angles at $f_{\rm samp}$ to get $(\iota_0, \vec s_1^{\,t[0]}, \vec s_2^{\,t[0]}, \phi_{\rm ref}^{(0)})$.
2. **Forward-evolve.** Run `forward_remap_t0_to_fref_batch` (NN) or `forward_remap_t0_to_fref_gwsur_batch` (gws). Get $(\vec\chi_1^{\,\rm copr}(t_{\rm ref}), \vec\chi_2^{\,\rm copr}(t_{\rm ref}), q(t_{\rm ref}), \Phi(t_{\rm ref}))$.
3. **Rotate $\hat N$ to the coprecessing frame.** $\hat N^{\rm inertial}$ from $(\iota_0, \phi_{\rm ref}^{(0)})$, then $\hat N^{\rm copr} = R(q(t_{\rm ref}))^{\!\top}\hat N^{\rm inertial}$.
4. **Read off $(\iota_{\rm tref}, \phi_{\rm ref}^{\rm tref})$.** $\iota_{\rm tref} = \arccos(\hat N^{\rm copr}_z)$, $\phi_{\rm ref}^{\rm tref} = (\pi/2 - \arctan_2(\hat N^{\rm copr}_y, \hat N^{\rm copr}_x)) \bmod 2\pi$.
5. **Inverse LAL.** Call `XLALSimInspiralTransformPrecessingWvf2PE` with $(\iota_{\rm tref}, \vec\chi_1^{\,\rm copr}(t_{\rm ref}), \vec\chi_2^{\,\rm copr}(t_{\rm ref}), m_1, m_2, f_{\rm ref}^{\rm tgt}, \phi_{\rm ref}^{\rm tref})$. Returns the new $(\theta_{JN}',\phi_{JL}',\theta_i',\phi_{12}',a_i')$.
6. **Overwrite posterior columns.** The bilby-standard columns `theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2`, `phase` (= $\phi_{\rm ref}'$), `reference_frequency` are overwritten; derived spin columns are regenerated by `generate_spin_parameters` at the new `reference_frequency`. The original `phase` is preserved as `phase_t0_remap` for diagnostic use.

## 5 Verification: round-trip and conserved quantities

The fixed pipeline has been checked numerically on the `prec3b_injection` posterior (12646 samples, gwsurrogate backend):

| Quantity | Status under remap | KS(t[0], remap) |
|----------|---------------------|------------------|
| $\chi_{\rm eff}$ | invariant | 0.03 |
| $\chi_p$ | invariant | 0.06 |
| $\theta_{JN}$ | conserved (small physical drift t[0]→tref) | 0.08 |
| $\theta_1, \theta_2, \phi_{12}$ | small physical drift | $\le 0.07$ |
| $a_1, a_2$ | exactly conserved | $\le 0.001$ |
| $\phi_{JL}$ | shifts by L-precession around J | 0.63 |
| $\phi_{\rm ref}$ | shifts by orbital advance + frame change | 0.08 |

The conservation of $\chi_{\rm eff} = (m_1\,\chi_{1z}+m_2\,\chi_{2z})/M$ is the most stringent algebraic check: any frame transformation that preserves $\hat L = \hat z$ leaves $\chi_{iz}$ unchanged, so $\chi_{\rm eff}$ in must equal $\chi_{\rm eff}$ out modulo the slow secular drift between t[0] and t_ref. KS = 0.03 confirms the spins are in fact in the $\hat L = \hat z$ frame as advertised.

A unit round-trip test in pseudocode (use case to embed in a test):

```python
# spins-at-t_ref in coprecessing frame, plus iota_tref, phase_tref
theta_jn_out, phi_jl_out, t1_out, t2_out, p12_out, a1_out, a2_out = \
    SimInspiralTransformPrecessingWvf2PE(
        iota_tref, *chiA_at_tref, *chiB_at_tref,
        m1, m2, f_ref_tgt, phase_tref)

# now the round-trip: forward LAL on the remapped angles at f_ref_tgt
# with phase_tref must reproduce chiA_at_tref, chiB_at_tref:
iota_check, *spins_check = bilby_to_lalsimulation_spins(
    theta_jn=theta_jn_out, phi_jl=phi_jl_out, tilt_1=t1_out,
    tilt_2=t2_out, phi_12=p12_out, a_1=a1_out, a_2=a2_out,
    mass_1=m1*MSUN, mass_2=m2*MSUN,
    reference_frequency=f_ref_tgt, phase=phase_tref)
assert np.allclose(spins_check[:3], chiA_at_tref, atol=1e-12)
assert np.allclose(spins_check[3:], chiB_at_tref, atol=1e-12)
assert np.isclose(iota_check, iota_tref, atol=1e-12)
```

This passes at floating-point precision, by construction.

## 6 NN backend caveat

The NN spin-trajectory model has training residual large enough on strongly-precessing systems to break $\chi_{\rm eff}$ conservation. Empirically, on `prec3b_injection` (a $q\approx2.5$, $\chi_p\approx 0.6$ system) the NN backend gives $\chi_{\rm eff}\approx 0.13$ where the true (gws) value is $0.35$, because the NN's predicted $\chi_{Az}(t_{\rm ref})$ has flipped from $\sim 0.35$ to $\sim 0.02$. This is **not** a remap-pipeline bug — the math of §4 is identical for both backends and produces correct geometry. It is the underlying NN spin model failing to integrate precessing dynamics accurately. Default backend is therefore `gwsurrogate`. The NN backend remains available, with a docstring warning, for sanity checks and for cases where backend-runtime cost matters.

## 7 Symbol glossary

| Symbol | Meaning |
|---|---|
| $\hat L(t)$ | unit orbital angular momentum direction at $t$ |
| $\hat n(t)$ | unit binary-separation direction $(\vec r_1-\vec r_2)/|\cdot|$ |
| $\hat N$ | line of sight (source $\to$ observer), frame-independent |
| $\hat J$ | unit total-angular-momentum direction |
| $\Phi(t)$ | orbital phase, $\Phi'=\omega_{\rm orb}$, $\Phi(t[0])=0$ |
| $\omega(t)$ | orbital angular frequency in $1/M$ |
| $\theta_{JN}$ | $\angle(\hat J, \hat N)$ — conserved by precession |
| $\iota$ | $\angle(\hat L, \hat N)$ at the relevant time slice — **not** conserved |
| $\theta_i$ | $\angle(\hat L, \vec\chi_i)$ — "tilt" |
| $\phi_{JL}$ | azimuth of $\hat L$ on its cone around $\hat J$ |
| $\phi_{12}$ | $\arg(\vec s_2)_{xy} - \arg(\vec s_1)_{xy}$ |
| $\phi_{\rm ref}$ | orbital phase such that $\hat n = \hat x \cos\phi_{\rm ref} + \hat y \sin\phi_{\rm ref}$ in LAL source frame |
| $q(t)$ | unit quaternion $(w,x,y,z)$, rotates copr→inertial |
| $R(q)$ | $3\times 3$ rotation matrix associated with $q$ |
| $\mathrm{R}_{\hat z}(\theta)$ | rotation by $\theta$ about $\hat z$ |
| $L_{\rm Newt}, L_{2{\rm PN}}, v_0$ | 2 PN expressions for $|\vec L|$ at $f_{\rm ref}$ |
| `t[0]` | start of NRSur7dq4 native grid, $\sim -4300\,M$ |
| `t_ref` | time at which $\omega(t)$ first equals $\pi f_{\rm ref} M_{\rm sec}$ |

## 8 References inside this repo

- `src/jax_nrsur7dq4_nn/forward_remap.py` — both forward-remap backends; returns `q_ref` and `orbphase_at_tref` per sample.
- `examples/remap_posterior_t0_to_fref.py` — orchestrates the per-posterior pipeline of §4.5.
- `examples/bilby_run_nrsur7dq4nn.py` — calls the script after sampling when `post_remap: true`.

## 9 References outside this repo

- LAL source: `lalsuite/lalsimulation/lib/LALSimInspiral.c`, `XLALSimInspiralTransformPrecessingNewInitialConditions` and `XLALSimInspiralTransformPrecessingWvf2PE`.
- gwsurrogate: `precessing_surrogate.py`, `dynamics_sur.__call__`.
- Schmidt, Hannam & Husa, "Towards models of gravitational waveforms from generic binaries: A simple approximate mapping between precessing and non-precessing inspiral signals", *Phys. Rev. D* 86, 104063 (2012) — original definition of the coprecessing frame.
