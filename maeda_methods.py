"""Méthodes numériques pour l'analyse NANUK–Maeda.

Toutes les fonctions de régression attendent des composantes colocalisées sur
les mêmes points et exprimées dans une même base vectorielle. Le facteur, le
R² et l'angle relatif sont invariants sous une rotation commune des deux champs.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


OMEGA = 7.292115e-5  # rad s-1
GRAVITY = 9.80665  # m s-2.  #Chloé


def _require_same_grid(*arrays: xr.DataArray) -> tuple[xr.DataArray, ...]:
    """Refuse l'alignement implicite et retire les coordonnées auxiliaires.

    Les champs NANUK issus de points U, V et T peuvent tous porter des
    coordonnées auxiliaires nommées ``nav_lon``/``nav_lat``. Après
    colocalisation, ces coordonnées d'origine ne décrivent plus le point du
    résultat et provoquent des ``MergeError`` lors de la création d'un Dataset.
    Les index dimensionnels (temps, y, x) restent strictement contrôlés.
    """
    try:
        aligned = xr.align(*arrays, join="exact", copy=False)
    except ValueError as exc:
        raise ValueError(
            "Les champs doivent avoir exactement les mêmes dimensions et "
            "coordonnées avant un calcul vectoriel."
        ) from exc

    dims = aligned[0].dims
    if any(array.dims != dims for array in aligned[1:]):
        raise ValueError(
            "Les composantes doivent avoir les mêmes dimensions, dans le même ordre."
        )
    cleaned = []
    for array in aligned:
        auxiliary = [name for name in array.coords if name not in array.dims]
        cleaned.append(array.reset_coords(auxiliary, drop=True) if auxiliary else array)
    return tuple(cleaned)


def assert_geographic_components(*arrays: xr.DataArray) -> None:
    """Vérifie le contrat de base des champs vectoriels préparés."""
    for array in arrays:
        basis = array.attrs.get("vector_basis")
        location = array.attrs.get("grid_location")
        if basis != "geographic_east_north":
            raise ValueError(
                f"{array.name or 'champ'}: vector_basis={basis!r}; "
                "la régression exige 'geographic_east_north'."
            )
        if location != "T":
            raise ValueError(
                f"{array.name or 'champ'}: grid_location={location!r}; "
                "la régression exige des composantes colocalisées au point T."
            )


def assert_compatible_components(*arrays: xr.DataArray) -> str:
    """Vérifie que tous les vecteurs partagent le point T et la même base."""
    bases = []
    for array in arrays:
        basis = array.attrs.get("vector_basis")
        location = array.attrs.get("grid_location")
        if not basis:
            raise ValueError(f"{array.name or 'champ'}: attribut vector_basis absent.")
        if location != "T":
            raise ValueError(
                f"{array.name or 'champ'}: grid_location={location!r}; "
                "la régression exige des composantes colocalisées au point T."
            )
        bases.append(basis)
    if len(set(bases)) != 1:
        raise ValueError(f"Bases vectorielles incompatibles: {sorted(set(bases))}.")
    return bases[0]


def grid_orientation_from_lonlat(
    longitude: xr.DataArray,
    latitude: xr.DataArray,
    *,
    x_dim: str = "x",
) -> tuple[xr.DataArray, xr.DataArray]:
    """Déduit l'angle de l'axe i local par rapport à l'Est géographique.

    La différence centrée ne replie pas les bords. Le saut de longitude à
    l'antiméridien est ramené dans [-180, 180].
    """
    longitude, latitude = _require_same_grid(longitude, latitude)
    if x_dim not in longitude.dims:
        raise ValueError(f"Dimension horizontale absente: {x_dim!r}.")
    dlon = longitude.shift({x_dim: -1}) - longitude.shift({x_dim: 1})
    dlat = latitude.shift({x_dim: -1}) - latitude.shift({x_dim: 1})
    dlon = (dlon + 180.0) % 360.0 - 180.0
    eastward = dlon * np.cos(np.deg2rad(latitude))
    alpha = np.arctan2(dlat, eastward)
    cosalpha, sinalpha = np.cos(alpha), np.sin(alpha)
    cosalpha.name, sinalpha.name = "cos_grid_angle", "sin_grid_angle"
    return cosalpha, sinalpha


def rotate_grid_to_geographic(
    u_grid: xr.DataArray,
    v_grid: xr.DataArray,
    cosalpha: xr.DataArray | np.ndarray,
    sinalpha: xr.DataArray | np.ndarray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Tourne la base locale (i, j) vers la base géographique (Est, Nord).

    ``alpha`` est l'angle trigonométrique entre l'axe i de la grille et l'Est.
    """
    u_grid, v_grid = _require_same_grid(u_grid, v_grid)
    if isinstance(cosalpha, xr.DataArray) and isinstance(sinalpha, xr.DataArray):
        try:
            u_grid, v_grid, cosalpha, sinalpha = xr.align(
                u_grid, v_grid, cosalpha, sinalpha, join="exact", copy=False
            )
        except ValueError as exc:
            raise ValueError(
                "Les angles de grille ne sont pas alignés avec les composantes U/V."
            ) from exc
    elif np.broadcast_shapes(u_grid.shape, np.shape(cosalpha), np.shape(sinalpha)) != u_grid.shape:
        raise ValueError("La forme des angles de grille n'est pas compatible avec U/V.")
    east = u_grid * cosalpha - v_grid * sinalpha
    north = u_grid * sinalpha + v_grid * cosalpha
    east.name = "eastward_component"
    north.name = "northward_component"
    for component in (east, north):
        component.attrs.update(vector_basis="geographic_east_north", grid_location="T")
    return east, north


def collocate_cgrid_to_t(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    x_dim: str = "x",
    y_dim: str = "y",
) -> tuple[xr.DataArray, xr.DataArray]:
    """Interpole simplement des composantes C-grid vers T sans repli périodique.

    Les premières colonne/ligne deviennent NaN : le bord n'est jamais connecté
    artificiellement au bord opposé.
    """
    if x_dim not in u.dims or y_dim not in v.dims:
        raise ValueError(f"Dimensions attendues absentes: x={x_dim!r}, y={y_dim!r}.")
    u_t = 0.5 * (u + u.shift({x_dim: 1}))
    v_t = 0.5 * (v + v.shift({y_dim: 1}))
    u_t.attrs.update(u.attrs)
    v_t.attrs.update(v.attrs)
    u_t.attrs["grid_location"] = "T"
    v_t.attrs["grid_location"] = "T"
    return u_t, v_t


def prepare_model_vector_on_t(
    u: xr.DataArray,
    v: xr.DataArray,
    cosalpha: xr.DataArray | np.ndarray,
    sinalpha: xr.DataArray | np.ndarray,
    *,
    x_dim: str = "x",
    y_dim: str = "y",
    already_on_t: bool = False,
    already_geographic: bool = False,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Colocalise et tourne un vecteur de modèle selon des choix explicites."""
    if not already_on_t:
        u, v = collocate_cgrid_to_t(u, v, x_dim=x_dim, y_dim=y_dim)
    if already_geographic:
        u, v = _require_same_grid(u, v)
        east, north = u.copy(), v.copy()
        for component in (east, north):
            component.attrs.update(
                vector_basis="geographic_east_north", grid_location="T"
            )
        return east, north
    return rotate_grid_to_geographic(u, v, cosalpha, sinalpha)


def mark_vector_basis_t(
    first: xr.DataArray,
    second: xr.DataArray,
    *,
    basis: str,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Marque deux composantes colocalisées avec une base commune explicite."""
    if not basis:
        raise ValueError("basis ne peut pas être vide.")
    first, second = _require_same_grid(first, second)
    first, second = first.copy(), second.copy()
    for component in (first, second):
        component.attrs.update(vector_basis=basis, grid_location="T")
    return first, second


def mark_geographic_t(
    east: xr.DataArray, north: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    """Marque des champs déjà vérifiés comme (Est, Nord) au point T."""
    return mark_vector_basis_t(east, north, basis="geographic_east_north")


def _centered_metric_derivative(
    field: xr.DataArray, metric: xr.DataArray, dim: str
) -> xr.DataArray:
    forward = field.shift({dim: -1})
    backward = field.shift({dim: 1})
    distance = metric.shift({dim: -1}) + metric.shift({dim: 1})
    return (forward - backward) / distance


def geostrophic_wind_from_mslp(
    pressure: xr.DataArray,
    latitude: xr.DataArray,
    e1t: xr.DataArray,
    e2t: xr.DataArray,
    cosalpha: xr.DataArray | np.ndarray,
    sinalpha: xr.DataArray | np.ndarray,
    *,
    x_dim: str = "x",
    y_dim: str = "y",
    air_density: float = 1.301,
    min_abs_coriolis: float = 1e-5,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Calcule le vent géostrophique depuis la MSLP sur la grille T.

    La pression doit être en Pa et les métriques ``e1t``/``e2t`` en mètres.
    Les gradients sont calculés dans la base locale de la grille, puis tournés
    vers (Est, Nord).
    """
    units = pressure.attrs.get("units", "").lower()
    if units and units not in {"pa", "pascal", "pascals"}:
        raise ValueError("La pression doit être fournie en Pa.")
    if air_density <= 0:
        raise ValueError("air_density doit être strictement positive.")

    dp_di = _centered_metric_derivative(pressure, e1t, x_dim)
    dp_dj = _centered_metric_derivative(pressure, e2t, y_dim)
    coriolis = 2.0 * OMEGA * np.sin(np.deg2rad(latitude))
    coriolis = coriolis.where(np.abs(coriolis) >= min_abs_coriolis)

    u_grid = -dp_dj / (air_density * coriolis)
    v_grid = dp_di / (air_density * coriolis)
    east, north = rotate_grid_to_geographic(
        u_grid, v_grid, cosalpha=cosalpha, sinalpha=sinalpha
    )
    east.name, north.name = "ug", "vg"
    east.attrs.update(units="m s-1", wind_type="geostrophic")
    north.attrs.update(units="m s-1", wind_type="geostrophic")
    return east, north


def geostrophic_current_from_ssh(  #Chloé
    ssh: xr.DataArray,
    latitude: xr.DataArray,
    e1t: xr.DataArray,
    e2t: xr.DataArray,
    cosalpha: xr.DataArray | np.ndarray,
    sinalpha: xr.DataArray | np.ndarray,
    *,
    x_dim: str = "x",
    y_dim: str = "y",
    min_abs_coriolis: float = 1e-5,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Calcule le courant géostrophique de surface depuis la SSH sur la grille T.

    La SSH doit être en m et les métriques ``e1t``/``e2t`` en mètres. Le
    modèle est uc = -(g/f) d(zeta)/dy, vc = (g/f) d(zeta)/dx (sous l'hypothèse que ρ 
    et g sont constants dans les quelques premiers mètres de l'océan). 
    Les gradients sont calculés dans la base locale de la grille, puis 
    tournés vers(Est, Nord). 
    """
    dp_di = _centered_metric_derivative(ssh, e1t, x_dim)
    dp_dj = _centered_metric_derivative(ssh, e2t, y_dim)
    coriolis = 2.0 * OMEGA * np.sin(np.deg2rad(latitude))
    coriolis = coriolis.where(np.abs(coriolis) >= min_abs_coriolis)

    u_grid = -GRAVITY * dp_dj / coriolis
    v_grid = GRAVITY * dp_di / coriolis
    u_grid.name, v_grid.name = "ug", "vg"
    u_grid.attrs.update(units="m s-1", current_type="geostrophic")
    v_grid.attrs.update(units="m s-1", current_type="geostrophic")
    return u_grid, v_grid



def _valid_observations(*arrays: xr.DataArray) -> xr.DataArray:
    valid = xr.ones_like(arrays[0], dtype=bool)
    for array in arrays:
        valid = valid & np.isfinite(array)
    return valid


def _vector_r2(
    U: xr.DataArray,
    V: xr.DataArray,
    U_pred: xr.DataArray,
    V_pred: xr.DataArray,
    valid: xr.DataArray,
    *,
    dim: str,
    variance_tol: float,
) -> xr.DataArray:
    mean_U = U.where(valid).mean(dim=dim)
    mean_V = V.where(valid).mean(dim=dim)
    residual = ((U - U_pred) ** 2 + (V - V_pred) ** 2).where(valid).sum(dim=dim)
    total = ((U - mean_U) ** 2 + (V - mean_V) ** 2).where(valid).sum(dim=dim)
    return (1.0 - residual / total).where(total > variance_tol)


def fit_maeda(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    dim: str = "time_counter",
    min_samples: int = 10,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
) -> xr.Dataset:
    """Ajuste Maeda sur des vecteurs colocalisés dans une même base."""
    U, V, u, v = _require_same_grid(U, V, u, v)
    if require_metadata:
        vector_basis = assert_compatible_components(U, V, u, v)
    else:
        vector_basis = U.attrs.get("vector_basis", "unchecked")
    if dim not in U.dims:
        raise ValueError(f"Dimension temporelle absente: {dim!r}.")

    valid = _valid_observations(U, V, u, v)
    n_valid = valid.sum(dim=dim)
    mean_U = U.where(valid).mean(dim=dim)
    mean_V = V.where(valid).mean(dim=dim)
    mean_u = u.where(valid).mean(dim=dim)
    mean_v = v.where(valid).mean(dim=dim)
    Ud, Vd = U - mean_U, V - mean_V
    ud, vd = u - mean_u, v - mean_v

    wind_ss = ((ud**2 + vd**2).where(valid)).sum(dim=dim)
    fit_valid = (n_valid >= min_samples) & (wind_ss > variance_tol)
    beta1 = (
        (Ud * ud + Vd * vd).where(valid).sum(dim=dim) / wind_ss
    ).where(fit_valid)
    beta2 = (
        (-Ud * vd + Vd * ud).where(valid).sum(dim=dim) / wind_ss
    ).where(fit_valid)
    alpha1 = mean_U - beta1 * mean_u + beta2 * mean_v
    alpha2 = mean_V - beta2 * mean_u - beta1 * mean_v
    U_pred = (beta1 * u - beta2 * v + alpha1).transpose(*u.dims)
    V_pred = (beta2 * u + beta1 * v + alpha2).transpose(*v.dims)
    R2 = _vector_r2(
        U, V, U_pred, V_pred, valid, dim=dim, variance_tol=variance_tol
    ).where(fit_valid)

    result = xr.Dataset(
        {
            "beta1": beta1,
            "beta2": beta2,
            "A": np.hypot(beta1, beta2),
            "theta_cw": -np.rad2deg(np.arctan2(beta2, beta1)),
            "alpha1": alpha1,
            "alpha2": alpha2,
            "U_pred": U_pred,
            "V_pred": V_pred,
            "R2": R2,
            "n_valid": n_valid,
            "fit_valid": fit_valid,
        }
    )
    result["A"].attrs.update(long_name="facteur d'amplitude du vent", units="1")
    result["theta_cw"].attrs.update(
        long_name="angle horaire du vent vers la glace", units="degree"
    )
    result.attrs.update(
        method="moindres carrés mensuels de Maeda",
        vector_basis=vector_basis,
        angle_convention="angle positif dans le sens horaire du vent vers la glace",
        min_samples=min_samples,
        variance_tol=variance_tol,
    )
    return result


def fit_maeda_with_current(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    *,
    dim: str = "time_counter",
    min_samples: int = 10,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
) -> xr.Dataset:
    """Cas 1.3 : ajuste vent, courant scalaire et intercept vectoriel.

    Le modèle est

    ``glace = A R(theta) vent + B courant + C``.

    ``B`` est un scalaire sans rotation additionnelle du courant. Les trois
    coefficients ``beta1``, ``beta2`` et ``B`` sont estimés simultanément par
    moindres carrés ; ils ne sont donc pas obtenus par une régression séquentielle.
    """
    U, V, u, v, current_u, current_v = _require_same_grid(
        U, V, u, v, current_u, current_v
    )
    if require_metadata:
        vector_basis = assert_compatible_components(
            U, V, u, v, current_u, current_v
        )
    else:
        vector_basis = U.attrs.get("vector_basis", "unchecked")
    if dim not in U.dims:
        raise ValueError(f"Dimension temporelle absente: {dim!r}.")

    valid = _valid_observations(U, V, u, v, current_u, current_v)
    n_valid = valid.sum(dim=dim)

    def centered(array: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
        mean = array.where(valid).mean(dim=dim)
        return array - mean, mean

    Ud, mean_U = centered(U)
    Vd, mean_V = centered(V)
    ud, mean_u = centered(u)
    vd, mean_v = centered(v)
    cud, mean_current_u = centered(current_u)
    cvd, mean_current_v = centered(current_v)

    wind_ss = ((ud**2 + vd**2).where(valid)).sum(dim=dim)
    current_ss = ((cud**2 + cvd**2).where(valid)).sum(dim=dim)
    wind_current_dot = ((ud * cud + vd * cvd).where(valid)).sum(dim=dim)
    wind_current_cross = ((-vd * cud + ud * cvd).where(valid)).sum(dim=dim)

    rhs_beta1 = ((Ud * ud + Vd * vd).where(valid)).sum(dim=dim)
    rhs_beta2 = ((-Ud * vd + Vd * ud).where(valid)).sum(dim=dim)
    rhs_current = ((Ud * cud + Vd * cvd).where(valid)).sum(dim=dim)

    # Complément de Schur du système normal 3 x 3. Il mesure l'information
    # propre au courant après retrait des deux composantes liées au vent.
    current_independent_ss = current_ss - (
        wind_current_dot**2 + wind_current_cross**2
    ) / wind_ss
    current_identifiability = (
        current_independent_ss / current_ss
    ).where(current_ss > variance_tol).clip(min=0.0, max=1.0)
    fit_valid = (
        (n_valid >= min_samples)
        & (wind_ss > variance_tol)
        & (current_independent_ss > variance_tol)
    )

    B = (
        (
            rhs_current
            - wind_current_dot * rhs_beta1 / wind_ss
            - wind_current_cross * rhs_beta2 / wind_ss
        )
        / current_independent_ss
    ).where(fit_valid)
    beta1 = ((rhs_beta1 - wind_current_dot * B) / wind_ss).where(fit_valid)
    beta2 = ((rhs_beta2 - wind_current_cross * B) / wind_ss).where(fit_valid)

    alpha1 = mean_U - beta1 * mean_u + beta2 * mean_v - B * mean_current_u
    alpha2 = mean_V - beta2 * mean_u - beta1 * mean_v - B * mean_current_v
    U_pred = (
        beta1 * u - beta2 * v + B * current_u + alpha1
    ).transpose(*U.dims)
    V_pred = (
        beta2 * u + beta1 * v + B * current_v + alpha2
    ).transpose(*V.dims)
    R2 = _vector_r2(
        U, V, U_pred, V_pred, valid, dim=dim, variance_tol=variance_tol
    ).where(fit_valid)

    result = xr.Dataset(
        {
            "beta1": beta1,
            "beta2": beta2,
            "A": np.hypot(beta1, beta2),
            "theta_cw": -np.rad2deg(np.arctan2(beta2, beta1)),
            "B": B,
            "alpha1": alpha1,
            "alpha2": alpha2,
            "U_pred": U_pred,
            "V_pred": V_pred,
            "R2": R2,
            "n_valid": n_valid,
            "fit_valid": fit_valid,
            "current_ss": current_ss,
            "current_independent_ss": current_independent_ss,
            "current_identifiability": current_identifiability,
        }
    )
    result["A"].attrs.update(long_name="facteur d'amplitude du vent", units="1")
    result["theta_cw"].attrs.update(
        long_name="angle horaire du vent vers la glace", units="degree"
    )
    result["B"].attrs.update(
        long_name="facteur d'amplitude du courant océanique", units="1"
    )
    result["current_ss"].attrs.update(
        long_name="énergie temporelle centrée du courant", units="m2 s-2"
    )
    result["current_independent_ss"].attrs.update(
        long_name="énergie du courant indépendante du vent", units="m2 s-2"
    )
    result["current_identifiability"].attrs.update(
        long_name="fraction du courant indépendante du vent", units="1"
    )
    result.attrs.update(
        method="moindres carrés mensuels de Maeda avec facteur scalaire du courant",
        equation="glace = A R(theta_cw) vent + B courant + C",
        vector_basis=vector_basis,
        angle_convention="angle positif dans le sens horaire du vent vers la glace",
        min_samples=min_samples,
        variance_tol=variance_tol,
    )
    return result


def fit_maeda_with_fixed_current(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    *,
    B: float = 1.0,
    dim: str = "time_counter",
    min_samples: int = 10,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
) -> xr.Dataset:
    """Cas 1.2 : ajuste le vent avec un facteur de courant fixé.

    Le modèle est ``glace = A R(theta) vent + B courant + C``. Le courant
    prescrit est d'abord retiré pour ajuster le vent et l'intercept, puis les
    prédictions et le R² sont reconstruits par rapport à la glace totale.
    """
    U, V, u, v, current_u, current_v = _require_same_grid(
        U, V, u, v, current_u, current_v
    )
    if not np.isfinite(B):
        raise ValueError("B doit être fini.")
    if require_metadata:
        vector_basis = assert_compatible_components(
            U, V, u, v, current_u, current_v
        )
    else:
        vector_basis = U.attrs.get("vector_basis", "unchecked")

    adjusted_U = U - B * current_u
    adjusted_V = V - B * current_v
    adjusted_U.attrs.update(U.attrs)
    adjusted_V.attrs.update(V.attrs)
    result = fit_maeda(
        adjusted_U,
        adjusted_V,
        u,
        v,
        dim=dim,
        min_samples=min_samples,
        variance_tol=variance_tol,
        require_metadata=require_metadata,
    )

    U_pred = (result["U_pred"] + B * current_u).transpose(*U.dims)
    V_pred = (result["V_pred"] + B * current_v).transpose(*V.dims)
    valid = _valid_observations(U, V, u, v, current_u, current_v)
    R2 = _vector_r2(
        U, V, U_pred, V_pred, valid, dim=dim, variance_tol=variance_tol
    ).where(result["fit_valid"])
    fixed_B = xr.full_like(result["beta1"], float(B)).where(result["fit_valid"])

    result["B"] = fixed_B
    result["U_pred"] = U_pred
    result["V_pred"] = V_pred
    result["R2"] = R2
    result["B"].attrs.update(
        long_name="facteur prescrit du courant océanique", units="1"
    )
    result.attrs.update(
        method="moindres carrés mensuels de Maeda avec facteur de courant fixé",
        equation="glace = A R(theta_cw) vent + B_fixe courant + C",
        vector_basis=vector_basis,
        fixed_B=float(B),
    )
    return result


def normalized_gaussian_filter(
    field: xr.DataArray,
    sigma_pixels: float | tuple[float, float],
    *,
    spatial_mask: xr.DataArray | None = None,
    spatial_dims: tuple[str, str] = ("y", "x"),
    truncate: float = 3.0,
    min_weight: float = 1e-6,
) -> xr.DataArray:
    """Filtre un champ 2D sans transformer les NaN ou la terre en zéros.

    Le numérateur ``filter(field * valid)`` est normalisé par
    ``filter(valid)``. ``sigma_pixels`` est l'écart-type du noyau gaussien en
    pixels de la grille fournie, après tout éventuel sous-échantillonnage.
    """
    from scipy.ndimage import gaussian_filter

    if field.dims != spatial_dims:
        raise ValueError(
            f"Le champ à filtrer doit avoir les dimensions {spatial_dims}; "
            f"dimensions reçues: {field.dims}."
        )
    if np.isscalar(sigma_pixels):
        sigma = (float(sigma_pixels), float(sigma_pixels))
    else:
        sigma = tuple(float(value) for value in sigma_pixels)
        if len(sigma) != 2:
            raise ValueError("sigma_pixels doit être un scalaire ou un couple (y, x).")
    if any(value < 0 for value in sigma):
        raise ValueError("sigma_pixels doit être positif ou nul.")

    if spatial_mask is None:
        mask = xr.ones_like(field, dtype=bool)
    else:
        try:
            field, mask = xr.align(field, spatial_mask, join="exact", copy=False)
        except ValueError as exc:
            raise ValueError(
                "Le masque spatial doit être exactement aligné avec le champ."
            ) from exc
        if mask.dims != spatial_dims:
            raise ValueError(
                f"Le masque doit avoir les dimensions {spatial_dims}; "
                f"dimensions reçues: {mask.dims}."
            )

    valid = np.isfinite(field.data) & np.asarray(mask.data, dtype=bool)
    if not any(sigma):
        filtered = np.where(valid, field.data, np.nan)
    else:
        numerator = gaussian_filter(
            np.where(valid, field.data, 0.0),
            sigma=sigma,
            mode="constant",
            cval=0.0,
            truncate=truncate,
        )
        denominator = gaussian_filter(
            valid.astype(float),
            sigma=sigma,
            mode="constant",
            cval=0.0,
            truncate=truncate,
        )
        filtered = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan, dtype=float),
            where=denominator > min_weight,
        )
        filtered = np.where(mask.data, filtered, np.nan)

    result = xr.DataArray(
        filtered,
        dims=field.dims,
        coords={dim: field.coords[dim] for dim in field.dims if dim in field.coords},
        name=field.name,
        attrs=field.attrs,
    )
    result.attrs.update(
        spatial_filter="normalized Gaussian",
        filter_sigma_pixels_y=sigma[0],
        filter_sigma_pixels_x=sigma[1],
        filter_truncate=truncate,
    )
    return result


def normalized_gaussian_effective_dof(
    spatial_mask: xr.DataArray,
    sigma_pixels: float | tuple[float, float],
    *,
    spatial_dims: tuple[str, str] = ("y", "x"),
    truncate: float = 3.0,
    min_weight: float = 1e-6,
) -> float:
    """Trace du lisseur gaussien normalisé sur les pixels valides.

    Cette trace est le nombre de degrés de liberté effectifs d'un champ
    spatial filtré. Le calcul tient compte des côtes, des trous du masque et
    de la renormalisation locale du noyau.
    """
    from scipy.ndimage import gaussian_filter

    if spatial_mask.dims != spatial_dims:
        raise ValueError(
            f"Le masque doit avoir les dimensions {spatial_dims}; "
            f"dimensions reçues: {spatial_mask.dims}."
        )
    if np.isscalar(sigma_pixels):
        sigma = (float(sigma_pixels), float(sigma_pixels))
    else:
        sigma = tuple(float(value) for value in sigma_pixels)
        if len(sigma) != 2:
            raise ValueError("sigma_pixels doit être un scalaire ou un couple (y, x).")
    if not np.all(np.isfinite(sigma)) or any(value < 0 for value in sigma):
        raise ValueError("sigma_pixels doit être fini, positif ou nul.")

    valid = np.asarray(spatial_mask.data, dtype=bool)
    if not any(sigma):
        return float(valid.sum())
    denominator = gaussian_filter(
        valid.astype(float),
        sigma=sigma,
        mode="constant",
        cval=0.0,
        truncate=truncate,
    )

    def central_weight(value: float) -> float:
        if value == 0:
            return 1.0
        radius = int(truncate * value + 0.5)
        offsets = np.arange(-radius, radius + 1, dtype=float)
        weights = np.exp(-0.5 * (offsets / value) ** 2)
        return float(1.0 / weights.sum())

    kernel_center = central_weight(sigma[0]) * central_weight(sigma[1])
    diagonal = np.divide(
        kernel_center,
        denominator,
        out=np.zeros_like(denominator),
        where=valid & (denominator > min_weight),
    )
    return float(diagonal[valid].sum())


def _profile_case1bis_intercept(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    beta1: xr.DataArray,
    beta2: xr.DataArray,
    B: xr.DataArray,
    *,
    dim: str,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Recalcule l'intercept du cas 1 bis pour des paramètres prescrits."""
    valid = _valid_observations(U, V, u, v, current_u, current_v)
    valid = valid & np.isfinite(beta1) & np.isfinite(beta2) & np.isfinite(B)
    n_valid = valid.sum(dim=dim)
    mean_U = U.where(valid).mean(dim=dim)
    mean_V = V.where(valid).mean(dim=dim)
    mean_u = u.where(valid).mean(dim=dim)
    mean_v = v.where(valid).mean(dim=dim)
    mean_current_u = current_u.where(valid).mean(dim=dim)
    mean_current_v = current_v.where(valid).mean(dim=dim)
    alpha1 = mean_U - beta1 * mean_u + beta2 * mean_v - B * mean_current_u
    alpha2 = mean_V - beta2 * mean_u - beta1 * mean_v - B * mean_current_v
    return alpha1, alpha2, n_valid


def predict_case1bis(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    beta1: xr.DataArray,
    beta2: xr.DataArray,
    B: xr.DataArray,
    alpha1: xr.DataArray,
    alpha2: xr.DataArray,
    *,
    dim: str = "time_counter",
    variance_tol: float = 1e-12,
) -> xr.Dataset:
    """Prédit et score le cas 1 bis avec des paramètres déjà estimés."""
    U, V, u, v, current_u, current_v = _require_same_grid(
        U, V, u, v, current_u, current_v
    )
    U_pred = (
        beta1 * u - beta2 * v + B * current_u + alpha1
    ).transpose(*U.dims)
    V_pred = (
        beta2 * u + beta1 * v + B * current_v + alpha2
    ).transpose(*V.dims)
    valid = _valid_observations(U, V, U_pred, V_pred)
    n_valid = valid.sum(dim=dim)
    squared_error = (
        ((U - U_pred) ** 2 + (V - V_pred) ** 2).where(valid)
    ).sum(dim=dim)
    rmse = np.sqrt(squared_error / (2 * n_valid)).where(n_valid > 0)
    R2 = _vector_r2(
        U, V, U_pred, V_pred, valid, dim=dim, variance_tol=variance_tol
    )
    return xr.Dataset(
        {
            "U_pred": U_pred,
            "V_pred": V_pred,
            "R2": R2,
            "rmse": rmse,
            "n_valid": n_valid,
            "squared_error": squared_error,
        }
    )


def cross_validate_case1bis_spatial_filters(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    filter_sigmas_pixels: Iterable[float],
    *,
    spatial_mask: xr.DataArray | None = None,
    dim: str = "time_counter",
    n_folds: int = 4,
    min_train_samples: int = 10,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
    fixed_B: float | None = None,
    min_target_std: float = 1e-4,
) -> xr.Dataset:
    """Validation croisée bloquée du cas 1 bis après filtrage des paramètres.

    Chaque pli ajuste d'abord ``beta1``, ``beta2`` et, sauf si ``fixed_B`` est
    fourni, ``B`` sur les jours d'apprentissage. Les champs libres sont
    filtrés, puis l'intercept est recalculé uniquement sur l'apprentissage.
    Les prédictions concaténées sont donc entièrement hors échantillon.
    """
    U, V, u, v, current_u, current_v = _require_same_grid(
        U, V, u, v, current_u, current_v
    )
    if require_metadata:
        vector_basis = assert_compatible_components(
            U, V, u, v, current_u, current_v
        )
    else:
        vector_basis = U.attrs.get("vector_basis", "unchecked")
    if dim not in U.dims:
        raise ValueError(f"Dimension temporelle absente: {dim!r}.")
    if fixed_B is not None and not np.isfinite(fixed_B):
        raise ValueError("fixed_B doit être fini.")
    if not np.isfinite(min_target_std) or min_target_std < 0:
        raise ValueError("min_target_std doit être fini, positif ou nul.")
    n_time = U.sizes[dim]
    if not 2 <= n_folds <= n_time:
        raise ValueError("n_folds doit être compris entre 2 et le nombre de dates.")

    spatial_dims = tuple(name for name in U.dims if name != dim)
    if spatial_dims != ("y", "x"):
        raise ValueError(
            "La validation spatiale attend des champs (time_counter, y, x)."
        )
    template = U.isel({dim: 0}, drop=True)
    if spatial_mask is None:
        spatial_mask = xr.ones_like(template, dtype=bool)
    else:
        try:
            template, spatial_mask = xr.align(
                template, spatial_mask, join="exact", copy=False
            )
        except ValueError as exc:
            raise ValueError(
                "Le masque spatial doit être exactement aligné avec les données."
            ) from exc
        spatial_mask = spatial_mask.astype(bool)

    sigmas = np.asarray(list(filter_sigmas_pixels), dtype=float)
    if sigmas.size == 0 or not np.all(np.isfinite(sigmas)) or np.any(sigmas < 0):
        raise ValueError("Fournir au moins une échelle finie, positive ou nulle.")
    fold_indices = [
        np.asarray(indices, dtype=int)
        for indices in np.array_split(np.arange(n_time), n_folds)
    ]

    scale_results = []
    all_indices = np.arange(n_time)
    for sigma in sigmas:
        prediction_parts = []
        parameter_parts = {"beta1": [], "beta2": [], "B": []}
        identifiability_parts = []
        for fold, validation_indices in enumerate(fold_indices):
            training_indices = np.setdiff1d(
                all_indices, validation_indices, assume_unique=True
            )
            training = [
                array.isel({dim: training_indices})
                for array in (U, V, u, v, current_u, current_v)
            ]
            if fixed_B is None:
                fitted = fit_maeda_with_current(
                    *training,
                    dim=dim,
                    min_samples=min_train_samples,
                    variance_tol=variance_tol,
                    require_metadata=require_metadata,
                )
                raw_B = fitted["B"]
                identifiability = fitted["current_identifiability"]
            else:
                adjusted_U = training[0] - fixed_B * training[4]
                adjusted_V = training[1] - fixed_B * training[5]
                adjusted_U.attrs.update(training[0].attrs)
                adjusted_V.attrs.update(training[1].attrs)
                fitted = fit_maeda(
                    adjusted_U,
                    adjusted_V,
                    training[2],
                    training[3],
                    dim=dim,
                    min_samples=min_train_samples,
                    variance_tol=variance_tol,
                    require_metadata=require_metadata,
                )
                raw_B = xr.full_like(fitted["beta1"], float(fixed_B))
                identifiability = xr.full_like(fitted["beta1"], np.nan)
            parameter_mask = spatial_mask & fitted["fit_valid"]
            beta1 = normalized_gaussian_filter(
                fitted["beta1"], sigma, spatial_mask=parameter_mask
            )
            beta2 = normalized_gaussian_filter(
                fitted["beta2"], sigma, spatial_mask=parameter_mask
            )
            B = (
                normalized_gaussian_filter(
                    raw_B, sigma, spatial_mask=parameter_mask
                )
                if fixed_B is None
                else raw_B.where(parameter_mask)
            )
            alpha1, alpha2, _ = _profile_case1bis_intercept(
                *training, beta1, beta2, B, dim=dim
            )
            validation = [
                array.isel({dim: validation_indices})
                for array in (U, V, u, v, current_u, current_v)
            ]
            prediction = predict_case1bis(
                *validation,
                beta1,
                beta2,
                B,
                alpha1,
                alpha2,
                dim=dim,
                variance_tol=variance_tol,
            )
            prediction_parts.append(prediction[["U_pred", "V_pred"]])
            for name, value in (("beta1", beta1), ("beta2", beta2), ("B", B)):
                parameter_parts[name].append(value.expand_dims(fold=[fold]))
            identifiability_parts.append(
                identifiability.expand_dims(fold=[fold])
            )

        predictions = xr.concat(prediction_parts, dim=dim).sortby(dim)
        valid = (
            _valid_observations(U, V, predictions["U_pred"], predictions["V_pred"])
            & spatial_mask
        )
        n_valid = valid.sum(dim=dim)
        squared_error = (
            (
                (U - predictions["U_pred"]) ** 2
                + (V - predictions["V_pred"]) ** 2
            ).where(valid)
        ).sum(dim=dim)
        mean_U = U.where(valid).mean(dim=dim)
        mean_V = V.where(valid).mean(dim=dim)
        total = (
            (U - mean_U) ** 2 + (V - mean_V) ** 2
        ).where(valid).sum(dim=dim)
        target_std = np.sqrt(total / (2 * n_valid)).where(n_valid > 0)
        R2 = (1.0 - squared_error / total).where(
            (total > variance_tol) & (target_std >= min_target_std)
        )
        rmse = np.sqrt(squared_error / (2 * n_valid)).where(n_valid > 0)
        global_residual = squared_error.sum(skipna=True)
        global_total = total.sum(skipna=True)
        global_count = n_valid.sum(skipna=True)

        global_R2 = (1.0 - global_residual / global_total).where(
            global_total > variance_tol
        )
        global_rmse = np.sqrt(global_residual / (2 * global_count)).where(
            global_count > 0
        )
        result = xr.Dataset(
            {
                "R2_cv": R2,
                "target_std_cv": target_std,
                "rmse_cv": rmse,
                "n_valid_cv": n_valid,
                "global_R2_cv": global_R2,
                "global_rmse_cv": global_rmse,
            }
        )
        for name, parts in parameter_parts.items():
            parameters = xr.concat(parts, dim="fold")
            result[f"{name}_fold_mean"] = parameters.mean("fold", skipna=True)
            result[f"{name}_fold_std"] = parameters.std("fold", skipna=True)
        identifiability = xr.concat(identifiability_parts, dim="fold")
        result["current_identifiability_fold_mean"] = identifiability.mean(
            "fold", skipna=True
        )
        result["current_identifiability_fold_std"] = identifiability.std(
            "fold", skipna=True
        )
        result["A_fold_mean"] = np.hypot(
            result["beta1_fold_mean"], result["beta2_fold_mean"]
        )
        result["theta_cw_fold_mean"] = -np.rad2deg(
            np.arctan2(result["beta2_fold_mean"], result["beta1_fold_mean"])
        )
        scale_results.append(result.expand_dims(filter_sigma_pixels=[sigma]))

    output = xr.concat(scale_results, dim="filter_sigma_pixels")
    output.attrs.update(
        method="validation croisée bloquée du cas 1 bis avec paramètres filtrés",
        equation="glace = beta(vent) + B courant + C",
        vector_basis=vector_basis,
        fixed_B="free" if fixed_B is None else float(fixed_B),
        n_folds=n_folds,
        min_train_samples=min_train_samples,
        variance_tol=variance_tol,
        min_target_std=min_target_std,
        filter_definition="écart-type du noyau gaussien normalisé, en pixels",
    )
    return output


def fit_maeda_with_rotated_current(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    *,
    dim: str = "time_counter",
    min_samples: int = 10,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
) -> xr.Dataset:
    """Cas 1.5 : ajuste une rotation-amplitude du vent et du courant.

    Le modèle est

    ``glace = A R(theta) vent + B R(phi) courant + C``.

    Les coefficients complexes du vent et du courant sont estimés
    simultanément. ``theta_cw`` et ``phi_cw`` suivent tous deux la convention
    positive dans le sens horaire.
    """
    U, V, u, v, current_u, current_v = _require_same_grid(
        U, V, u, v, current_u, current_v
    )
    if require_metadata:
        vector_basis = assert_compatible_components(
            U, V, u, v, current_u, current_v
        )
    else:
        vector_basis = U.attrs.get("vector_basis", "unchecked")
    if dim not in U.dims:
        raise ValueError(f"Dimension temporelle absente: {dim!r}.")

    valid = _valid_observations(U, V, u, v, current_u, current_v)
    n_valid = valid.sum(dim=dim)

    def centered(array: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
        mean = array.where(valid).mean(dim=dim)
        return array - mean, mean

    Ud, mean_U = centered(U)
    Vd, mean_V = centered(V)
    ud, mean_u = centered(u)
    vd, mean_v = centered(v)
    cud, mean_current_u = centered(current_u)
    cvd, mean_current_v = centered(current_v)

    wind_ss = ((ud**2 + vd**2).where(valid)).sum(dim=dim)
    current_ss = ((cud**2 + cvd**2).where(valid)).sum(dim=dim)
    cross_real = ((ud * cud + vd * cvd).where(valid)).sum(dim=dim)
    cross_imag = ((ud * cvd - vd * cud).where(valid)).sum(dim=dim)

    wind_rhs_real = ((Ud * ud + Vd * vd).where(valid)).sum(dim=dim)
    wind_rhs_imag = ((Vd * ud - Ud * vd).where(valid)).sum(dim=dim)
    current_rhs_real = ((Ud * cud + Vd * cvd).where(valid)).sum(dim=dim)
    current_rhs_imag = ((Vd * cud - Ud * cvd).where(valid)).sum(dim=dim)

    current_independent_ss = current_ss - (
        cross_real**2 + cross_imag**2
    ) / wind_ss
    current_identifiability = (
        current_independent_ss / current_ss
    ).where(current_ss > variance_tol).clip(min=0.0, max=1.0)
    determinant = wind_ss * current_independent_ss
    fit_valid = (
        (n_valid >= min_samples)
        & (wind_ss > variance_tol)
        & (current_independent_ss > variance_tol)
    )

    # Solution des équations normales complexes 2 x 2, écrite en réel afin
    # de conserver des DataArray réels et des métadonnées xarray simples.
    beta1 = (
        current_ss * wind_rhs_real
        - cross_real * current_rhs_real
        + cross_imag * current_rhs_imag
    ) / determinant
    beta2 = (
        current_ss * wind_rhs_imag
        - cross_real * current_rhs_imag
        - cross_imag * current_rhs_real
    ) / determinant
    gamma1 = (
        wind_ss * current_rhs_real
        - cross_real * wind_rhs_real
        - cross_imag * wind_rhs_imag
    ) / determinant
    gamma2 = (
        wind_ss * current_rhs_imag
        - cross_real * wind_rhs_imag
        + cross_imag * wind_rhs_real
    ) / determinant
    beta1, beta2, gamma1, gamma2 = (
        coefficient.where(fit_valid)
        for coefficient in (beta1, beta2, gamma1, gamma2)
    )

    alpha1 = (
        mean_U - beta1 * mean_u + beta2 * mean_v
        - gamma1 * mean_current_u + gamma2 * mean_current_v
    )
    alpha2 = (
        mean_V - beta2 * mean_u - beta1 * mean_v
        - gamma2 * mean_current_u - gamma1 * mean_current_v
    )
    U_pred = (
        beta1 * u - beta2 * v
        + gamma1 * current_u - gamma2 * current_v + alpha1
    ).transpose(*U.dims)
    V_pred = (
        beta2 * u + beta1 * v
        + gamma2 * current_u + gamma1 * current_v + alpha2
    ).transpose(*V.dims)
    R2 = _vector_r2(
        U, V, U_pred, V_pred, valid, dim=dim, variance_tol=variance_tol
    ).where(fit_valid)

    result = xr.Dataset(
        {
            "beta1": beta1,
            "beta2": beta2,
            "A": np.hypot(beta1, beta2),
            "theta_cw": -np.rad2deg(np.arctan2(beta2, beta1)),
            "gamma1": gamma1,
            "gamma2": gamma2,
            "B": np.hypot(gamma1, gamma2),
            "phi_cw": -np.rad2deg(np.arctan2(gamma2, gamma1)),
            "alpha1": alpha1,
            "alpha2": alpha2,
            "U_pred": U_pred,
            "V_pred": V_pred,
            "R2": R2,
            "n_valid": n_valid,
            "fit_valid": fit_valid,
            "current_ss": current_ss,
            "current_independent_ss": current_independent_ss,
            "current_identifiability": current_identifiability,
        }
    )
    result["A"].attrs.update(long_name="facteur d'amplitude du vent", units="1")
    result["theta_cw"].attrs.update(
        long_name="angle horaire du vent vers la glace", units="degree"
    )
    result["B"].attrs.update(
        long_name="facteur d'amplitude du courant océanique", units="1"
    )
    result["phi_cw"].attrs.update(
        long_name="angle horaire du courant vers la glace", units="degree"
    )
    result["current_ss"].attrs.update(
        long_name="énergie temporelle centrée du courant", units="m2 s-2"
    )
    result["current_independent_ss"].attrs.update(
        long_name="énergie du courant indépendante du vent", units="m2 s-2"
    )
    result["current_identifiability"].attrs.update(
        long_name="fraction du courant indépendante du vent", units="1"
    )
    result.attrs.update(
        method="moindres carrés mensuels de Maeda avec rotation du courant océanique",
        equation="glace = A R(theta_cw) vent + B R(phi_cw) courant + C",
        vector_basis=vector_basis,
        angle_convention="angle positif dans le sens horaire",
        min_samples=min_samples,
        variance_tol=variance_tol,
    )
    return result


def fit_maeda_with_rotated_fixed_current(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    *,
    B: float = 1.0,
    dim: str = "time_counter",
    min_samples: int = 10,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
) -> xr.Dataset:
    """ cas 1.4 : Ajuste les rotations du vent et du courant avec amplitude B fixée.

    Le modèle est ``glace = A R(theta) vent + B R(phi) courant + C``.
    Après projection du courant hors du sous-espace complexe du vent, la phase
    optimale du courant est donnée analytiquement par la covariance résiduelle.
    Il n'y a donc pas d'optimisation angulaire itérative.
    """
    U, V, u, v, current_u, current_v = _require_same_grid(
        U, V, u, v, current_u, current_v
    )
    if not np.isfinite(B) or B < 0:
        raise ValueError("B doit être fini et positif ou nul.")
    if require_metadata:
        vector_basis = assert_compatible_components(
            U, V, u, v, current_u, current_v
        )
    else:
        vector_basis = U.attrs.get("vector_basis", "unchecked")
    if dim not in U.dims:
        raise ValueError(f"Dimension temporelle absente: {dim!r}.")

    valid = _valid_observations(U, V, u, v, current_u, current_v)
    n_valid = valid.sum(dim=dim)

    def centered(array: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
        mean = array.where(valid).mean(dim=dim)
        return array - mean, mean

    Ud, mean_U = centered(U)
    Vd, mean_V = centered(V)
    ud, mean_u = centered(u)
    vd, mean_v = centered(v)
    cud, mean_current_u = centered(current_u)
    cvd, mean_current_v = centered(current_v)

    wind_ss = ((ud**2 + vd**2).where(valid)).sum(dim=dim)
    current_ss = ((cud**2 + cvd**2).where(valid)).sum(dim=dim)
    cross_real = ((ud * cud + vd * cvd).where(valid)).sum(dim=dim)
    cross_imag = ((ud * cvd - vd * cud).where(valid)).sum(dim=dim)
    wind_rhs_real = ((Ud * ud + Vd * vd).where(valid)).sum(dim=dim)
    wind_rhs_imag = ((Vd * ud - Ud * vd).where(valid)).sum(dim=dim)
    current_rhs_real = ((Ud * cud + Vd * cvd).where(valid)).sum(dim=dim)
    current_rhs_imag = ((Vd * cud - Ud * cvd).where(valid)).sum(dim=dim)

    current_independent_ss = current_ss - (
        cross_real**2 + cross_imag**2
    ) / wind_ss
    current_identifiability = (
        current_independent_ss / current_ss
    ).where(current_ss > variance_tol).clip(min=0.0, max=1.0)
    gamma_rhs_real = (
        current_rhs_real
        - cross_real * wind_rhs_real / wind_ss
        - cross_imag * wind_rhs_imag / wind_ss
    )
    gamma_rhs_imag = (
        current_rhs_imag
        - cross_real * wind_rhs_imag / wind_ss
        + cross_imag * wind_rhs_real / wind_ss
    )
    gamma_rhs_norm = np.hypot(gamma_rhs_real, gamma_rhs_imag)
    fit_valid = (
        (n_valid >= min_samples)
        & (wind_ss > variance_tol)
        & (current_independent_ss > variance_tol)
        & ((gamma_rhs_norm > variance_tol) | (B == 0))
    )

    if B == 0:
        gamma1 = xr.zeros_like(gamma_rhs_real).where(fit_valid)
        gamma2 = xr.zeros_like(gamma_rhs_imag).where(fit_valid)
    else:
        gamma1 = (B * gamma_rhs_real / gamma_rhs_norm).where(fit_valid)
        gamma2 = (B * gamma_rhs_imag / gamma_rhs_norm).where(fit_valid)
    beta1 = (
        (wind_rhs_real - cross_real * gamma1 + cross_imag * gamma2) / wind_ss
    ).where(fit_valid)
    beta2 = (
        (wind_rhs_imag - cross_real * gamma2 - cross_imag * gamma1) / wind_ss
    ).where(fit_valid)

    alpha1 = (
        mean_U - beta1 * mean_u + beta2 * mean_v
        - gamma1 * mean_current_u + gamma2 * mean_current_v
    )
    alpha2 = (
        mean_V - beta2 * mean_u - beta1 * mean_v
        - gamma2 * mean_current_u - gamma1 * mean_current_v
    )
    U_pred = (
        beta1 * u - beta2 * v
        + gamma1 * current_u - gamma2 * current_v + alpha1
    ).transpose(*U.dims)
    V_pred = (
        beta2 * u + beta1 * v
        + gamma2 * current_u + gamma1 * current_v + alpha2
    ).transpose(*V.dims)
    R2 = _vector_r2(
        U, V, U_pred, V_pred, valid, dim=dim, variance_tol=variance_tol
    ).where(fit_valid)

    result = xr.Dataset(
        {
            "beta1": beta1,
            "beta2": beta2,
            "A": np.hypot(beta1, beta2),
            "theta_cw": -np.rad2deg(np.arctan2(beta2, beta1)),
            "gamma1": gamma1,
            "gamma2": gamma2,
            "B": np.hypot(gamma1, gamma2),
            "phi_cw": -np.rad2deg(np.arctan2(gamma2, gamma1)),
            "alpha1": alpha1,
            "alpha2": alpha2,
            "U_pred": U_pred,
            "V_pred": V_pred,
            "R2": R2,
            "n_valid": n_valid,
            "fit_valid": fit_valid,
            "current_ss": current_ss,
            "current_independent_ss": current_independent_ss,
            "current_identifiability": current_identifiability,
        }
    )
    result["A"].attrs.update(long_name="facteur d'amplitude du vent", units="1")
    result["theta_cw"].attrs.update(
        long_name="angle horaire du vent vers la glace", units="degree"
    )
    result["B"].attrs.update(
        long_name="facteur prescrit du courant océanique", units="1"
    )
    result["phi_cw"].attrs.update(
        long_name="angle horaire du courant vers la glace", units="degree"
    )
    result.attrs.update(
        method="moindres carrés avec rotation du courant et amplitude fixée",
        equation="glace = A R(theta_cw) vent + B_fixe R(phi_cw) courant + C",
        vector_basis=vector_basis,
        fixed_B=float(B),
        angle_convention="angle positif dans le sens horaire",
        min_samples=min_samples,
        variance_tol=variance_tol,
    )
    return result


def _profile_case1_intercept(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    beta1: xr.DataArray,
    beta2: xr.DataArray,
    gamma1: xr.DataArray,
    gamma2: xr.DataArray,
    *,
    dim: str,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Profile l'intercept pour la forme complexe commune aux cinq cas 1."""
    valid = _valid_observations(U, V, u, v, current_u, current_v)
    valid = (
        valid
        & np.isfinite(beta1)
        & np.isfinite(beta2)
        & np.isfinite(gamma1)
        & np.isfinite(gamma2)
    )
    mean_U = U.where(valid).mean(dim=dim)
    mean_V = V.where(valid).mean(dim=dim)
    mean_u = u.where(valid).mean(dim=dim)
    mean_v = v.where(valid).mean(dim=dim)
    mean_current_u = current_u.where(valid).mean(dim=dim)
    mean_current_v = current_v.where(valid).mean(dim=dim)
    alpha1 = (
        mean_U - beta1 * mean_u + beta2 * mean_v
        - gamma1 * mean_current_u + gamma2 * mean_current_v
    )
    alpha2 = (
        mean_V - beta2 * mean_u - beta1 * mean_v
        - gamma2 * mean_current_u - gamma1 * mean_current_v
    )
    return alpha1, alpha2


def _predict_case1_coefficients(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    beta1: xr.DataArray,
    beta2: xr.DataArray,
    gamma1: xr.DataArray,
    gamma2: xr.DataArray,
    alpha1: xr.DataArray,
    alpha2: xr.DataArray,
) -> xr.Dataset:
    """Prédit la glace pour des coefficients complexes prescrits."""
    U_pred = (
        beta1 * u - beta2 * v
        + gamma1 * current_u - gamma2 * current_v + alpha1
    ).transpose(*U.dims)
    V_pred = (
        beta2 * u + beta1 * v
        + gamma2 * current_u + gamma1 * current_v + alpha2
    ).transpose(*V.dims)
    return xr.Dataset({"U_pred": U_pred, "V_pred": V_pred})


def _circular_fold_statistics(
    first: xr.DataArray,
    second: xr.DataArray,
    *,
    variance_tol: float,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Amplitude moyenne, angle horaire moyen et écart-type circulaire."""
    amplitude = np.hypot(first, second)
    valid = amplitude > variance_tol
    unit_first = (first / amplitude).where(valid)
    unit_second = (second / amplitude).where(valid)
    mean_first = unit_first.mean("fold", skipna=True)
    mean_second = unit_second.mean("fold", skipna=True)
    resultant = np.hypot(mean_first, mean_second).clip(min=1e-12, max=1.0)
    angle_cw = -np.rad2deg(np.arctan2(mean_second, mean_first))
    circular_std = np.rad2deg(np.sqrt(-2.0 * np.log(resultant)))
    has_direction = valid.any("fold")
    return (
        amplitude.mean("fold", skipna=True),
        angle_cw.where(has_direction),
        circular_std.where(has_direction),
    )


# def cross_validate_case1_spatial_filters(
#     U: xr.DataArray,
#     V: xr.DataArray,
#     u: xr.DataArray,
#     v: xr.DataArray,
#     current_u: xr.DataArray,
#     current_v: xr.DataArray,
#     filter_sigmas_pixels: Iterable[float],
#     *,
#     model: str,
#     spatial_mask: xr.DataArray | None = None,
#     dim: str = "time_counter",
#     n_folds: int = 4,
#     min_train_samples: int = 10,
#     variance_tol: float = 1e-12,
#     require_metadata: bool = True,
#     min_target_std: float = 1e-4,
# ) -> xr.Dataset:
#     """Évalue hors échantillon les cas 1.1–1.5 après filtrage spatial.

#     Les coefficients cartésiens ``beta1/beta2`` du vent sont toujours
#     filtrés. Selon le modèle, les coefficients du courant sont absents,
#     prescrits, scalaires ou complexes. Pour le cas 1.4, ``gamma1/gamma2``
#     sont filtrés puis renormalisés afin de conserver exactement ``B=1``.

#     Chaque ajustement de pli est effectué une seule fois puis réutilisé pour
#     toutes les échelles de filtre. L'intercept local est reprofilé sur les
#     seules dates d'apprentissage après chaque filtrage.
#     """
#     model_labels = {
#         "1.1": "Maeda original",
#         "1.2": "courant non tourné, B=1",
#         "1.3": "courant non tourné, B libre",
#         "1.4": "courant tourné, B=1",
#         "1.5": "courant tourné, B libre",
#     }
#     if model not in model_labels:
#         raise ValueError(f"Modèle inconnu {model!r}; choisir parmi {tuple(model_labels)}.")
#     U, V, u, v, current_u, current_v = _require_same_grid(
#         U, V, u, v, current_u, current_v
#     )
#     if require_metadata:
#         vector_basis = assert_compatible_components(
#             U, V, u, v, current_u, current_v
#         )
#     else:
#         vector_basis = U.attrs.get("vector_basis", "unchecked")
#     if dim not in U.dims:
#         raise ValueError(f"Dimension temporelle absente: {dim!r}.")
#     if not np.isfinite(min_target_std) or min_target_std < 0:
#         raise ValueError("min_target_std doit être fini, positif ou nul.")
#     n_time = U.sizes[dim]
#     if not 2 <= n_folds <= n_time:
#         raise ValueError("n_folds doit être compris entre 2 et le nombre de dates.")
#     spatial_dims = tuple(name for name in U.dims if name != dim)
#     if spatial_dims != ("y", "x"):
#         raise ValueError("La validation spatiale attend (time_counter, y, x).")

#     template = U.isel({dim: 0}, drop=True)
#     if spatial_mask is None:
#         spatial_mask = xr.ones_like(template, dtype=bool)
#     else:
#         try:
#             template, spatial_mask = xr.align(
#                 template, spatial_mask, join="exact", copy=False
#             )
#         except ValueError as exc:
#             raise ValueError(
#                 "Le masque spatial doit être exactement aligné avec les données."
#             ) from exc
#         spatial_mask = spatial_mask.astype(bool)

#     sigmas = np.asarray(list(filter_sigmas_pixels), dtype=float)
#     if sigmas.size == 0 or not np.all(np.isfinite(sigmas)) or np.any(sigmas < 0):
#         raise ValueError("Fournir au moins une échelle finie, positive ou nulle.")
#     fold_indices = [
#         np.asarray(indices, dtype=int)
#         for indices in np.array_split(np.arange(n_time), n_folds)
#     ]
#     all_indices = np.arange(n_time)
#     fold_fits = []
#     for fold, validation_indices in enumerate(fold_indices):
#         training_indices = np.setdiff1d(
#             all_indices, validation_indices, assume_unique=True
#         )
#         training = tuple(
#             array.isel({dim: training_indices})
#             for array in (U, V, u, v, current_u, current_v)
#         )
#         common = dict(
#             dim=dim,
#             min_samples=min_train_samples,
#             variance_tol=variance_tol,
#             require_metadata=require_metadata,
#         )
#         if model == "1.1":
#             fitted = fit_maeda(*training[:4], **common)
#         elif model == "1.2":
#             fitted = fit_maeda_with_fixed_current(*training, B=1.0, **common)
#         elif model == "1.3":
#             fitted = fit_maeda_with_current(*training, **common)
#         elif model == "1.4":
#             fitted = fit_maeda_with_rotated_fixed_current(
#                 *training, B=1.0, **common
#             )
#         else:
#             fitted = fit_maeda_with_rotated_current(*training, **common)
#         keep = [
#             name
#             for name in (
#                 "beta1", "beta2", "B", "gamma1", "gamma2", "fit_valid",
#                 "current_identifiability",
#             )
#             if name in fitted
#         ]
#         fold_fits.append(
#             {
#                 "fold": fold,
#                 "training": training,
#                 "validation_indices": validation_indices,
#                 "fitted": fitted[keep],
#             }
#         )

#     scale_results = []
#     for sigma in sigmas:
#         prediction_parts = []
#         parameter_parts = {name: [] for name in ("beta1", "beta2", "gamma1", "gamma2")}
#         identifiability_parts = []
#         for fold_fit in fold_fits:
#             fold = fold_fit["fold"]
#             training = fold_fit["training"]
#             fitted = fold_fit["fitted"]
#             parameter_mask = spatial_mask & fitted["fit_valid"]
#             beta1 = normalized_gaussian_filter(
#                 fitted["beta1"], sigma, spatial_mask=parameter_mask
#             )
#             beta2 = normalized_gaussian_filter(
#                 fitted["beta2"], sigma, spatial_mask=parameter_mask
#             )

#             if model == "1.1":
#                 gamma1 = xr.zeros_like(beta1).where(parameter_mask)
#                 gamma2 = xr.zeros_like(beta2).where(parameter_mask)
#             elif model == "1.2":
#                 gamma1 = xr.ones_like(beta1).where(parameter_mask)
#                 gamma2 = xr.zeros_like(beta2).where(parameter_mask)
#             elif model == "1.3":
#                 gamma1 = normalized_gaussian_filter(
#                     fitted["B"], sigma, spatial_mask=parameter_mask
#                 )
#                 gamma2 = xr.zeros_like(gamma1).where(parameter_mask)
#             else:
#                 gamma1 = normalized_gaussian_filter(
#                     fitted["gamma1"], sigma, spatial_mask=parameter_mask
#                 )
#                 gamma2 = normalized_gaussian_filter(
#                     fitted["gamma2"], sigma, spatial_mask=parameter_mask
#                 )
#                 if model == "1.4":
#                     gamma_norm = np.hypot(gamma1, gamma2)
#                     gamma1 = (gamma1 / gamma_norm).where(
#                         parameter_mask & (gamma_norm > variance_tol)
#                     )
#                     gamma2 = (gamma2 / gamma_norm).where(
#                         parameter_mask & (gamma_norm > variance_tol)
#                     )

#             alpha1, alpha2 = _profile_case1_intercept(
#                 *training, beta1, beta2, gamma1, gamma2, dim=dim
#             )
#             validation = tuple(
#                 array.isel({dim: fold_fit["validation_indices"]})
#                 for array in (U, V, u, v, current_u, current_v)
#             )
#             prediction_parts.append(
#                 _predict_case1_coefficients(
#                     *validation, beta1, beta2, gamma1, gamma2, alpha1, alpha2
#                 )
#             )
#             for name, value in (
#                 ("beta1", beta1), ("beta2", beta2),
#                 ("gamma1", gamma1), ("gamma2", gamma2),
#             ):
#                 parameter_parts[name].append(value.expand_dims(fold=[fold]))
#             identifiability = fitted.get(
#                 "current_identifiability", xr.full_like(beta1, np.nan)
#             )
#             identifiability_parts.append(identifiability.expand_dims(fold=[fold]))

#         predictions = xr.concat(prediction_parts, dim=dim).sortby(dim)
#         valid = (
#             _valid_observations(U, V, predictions["U_pred"], predictions["V_pred"])
#             & spatial_mask
#         )
#         n_valid = valid.sum(dim=dim)
#         squared_error = (
#             ((U - predictions["U_pred"]) ** 2 + (V - predictions["V_pred"]) ** 2)
#             .where(valid)
#             .sum(dim=dim)
#         )
#         mean_U = U.where(valid).mean(dim=dim)
#         mean_V = V.where(valid).mean(dim=dim)
#         total = (((U - mean_U) ** 2 + (V - mean_V) ** 2).where(valid)).sum(dim=dim)
#         target_std = np.sqrt(total / (2 * n_valid)).where(n_valid > 0)
#         R2 = (1.0 - squared_error / total).where(
#             (total > variance_tol) & (target_std >= min_target_std)
#         )
#         rmse = np.sqrt(squared_error / (2 * n_valid)).where(n_valid > 0)
#         global_residual = squared_error.sum(skipna=True)
#         global_total = total.sum(skipna=True)
#         global_count = n_valid.sum(skipna=True)
#         result = xr.Dataset(
#             {
#                 "R2_cv": R2,
#                 "target_std_cv": target_std,
#                 "rmse_cv": rmse,
#                 "n_valid_cv": n_valid,
#                 "global_R2_cv": (1.0 - global_residual / global_total).where(
#                     global_total > variance_tol
#                 ),
#                 "global_rmse_cv": np.sqrt(global_residual / (2 * global_count)).where(
#                     global_count > 0
#                 ),
#             }
#         )
#         stacked = {}
#         for name, parts in parameter_parts.items():
#             stacked[name] = xr.concat(parts, dim="fold")
#             result[f"{name}_fold_mean"] = stacked[name].mean("fold", skipna=True)
#             result[f"{name}_fold_std"] = stacked[name].std("fold", skipna=True)
#         result["A_fold_mean"], result["theta_cw_fold_mean"], result["theta_cw_fold_circular_std"] = _circular_fold_statistics(
#             stacked["beta1"], stacked["beta2"], variance_tol=variance_tol
#         )
#         result["B_fold_mean"], result["phi_cw_fold_mean"], result["phi_cw_fold_circular_std"] = _circular_fold_statistics(
#             stacked["gamma1"], stacked["gamma2"], variance_tol=variance_tol
#         )
#         result["beta_fold_vector_std"] = np.hypot(
#             result["beta1_fold_std"], result["beta2_fold_std"]
#         )
#         result["gamma_fold_vector_std"] = np.hypot(
#             result["gamma1_fold_std"], result["gamma2_fold_std"]
#         )
#         identifiability = xr.concat(identifiability_parts, dim="fold")
#         result["current_identifiability_fold_mean"] = identifiability.mean(
#             "fold", skipna=True
#         )
#         result["current_identifiability_fold_std"] = identifiability.std(
#             "fold", skipna=True
#         )
#         scale_results.append(result.expand_dims(filter_sigma_pixels=[sigma]))

#     output = xr.concat(scale_results, dim="filter_sigma_pixels")
#     output.attrs.update(
#         method="validation croisée bloquée des cas 1 avec paramètres filtrés",
#         model=model,
#         model_label=model_labels[model],
#         vector_basis=vector_basis,
#         n_folds=n_folds,
#         min_train_samples=min_train_samples,
#         variance_tol=variance_tol,
#         min_target_std=min_target_std,
#         filter_definition="écart-type du noyau gaussien normalisé, en pixels",
#         intercept="reprofilé localement sur chaque bloc d'apprentissage",
#     )
#     return output


def cross_validate_case1_spatial_filters(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    filter_sigmas_pixels: Iterable[float],
    *,
    model: str,
    spatial_mask: xr.DataArray | None = None,
    dim: str = "time_counter",
    n_folds: int = 4,
    min_train_samples: int = 10,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
    min_target_std: float = 1e-4,
) -> xr.Dataset:
    """Évalue hors échantillon les cas 1.1–1.5 après filtrage spatial.

    Les coefficients cartésiens ``beta1/beta2`` du vent sont toujours
    filtrés. Selon le modèle, les coefficients du courant sont absents,
    prescrits, scalaires ou complexes. Pour le cas 1.4, ``gamma1/gamma2``
    sont filtrés puis renormalisés afin de conserver exactement ``B=1``.

    Chaque ajustement de pli est effectué une seule fois puis réutilisé pour
    toutes les échelles de filtre. L'intercept local est reprofilé sur les
    seules dates d'apprentissage après chaque filtrage.
    """
    model_labels = {
        "1.1": "Maeda original",
        "1.2": "courant non tourné, B=1",
        "1.3": "courant non tourné, B libre",
        "1.4": "courant tourné, B=1",
        "1.5": "courant tourné, B libre",
    }
    if model not in model_labels:
        raise ValueError(f"Modèle inconnu {model!r}; choisir parmi {tuple(model_labels)}.")
    U, V, u, v, current_u, current_v = _require_same_grid(
        U, V, u, v, current_u, current_v
    )
    if require_metadata:
        vector_basis = assert_compatible_components(
            U, V, u, v, current_u, current_v
        )
    else:
        vector_basis = U.attrs.get("vector_basis", "unchecked")
    if dim not in U.dims:
        raise ValueError(f"Dimension temporelle absente: {dim!r}.")
    if not np.isfinite(min_target_std) or min_target_std < 0:
        raise ValueError("min_target_std doit être fini, positif ou nul.")
    n_time = U.sizes[dim]
    if not 2 <= n_folds <= n_time:
        raise ValueError("n_folds doit être compris entre 2 et le nombre de dates.")
    spatial_dims = tuple(name for name in U.dims if name != dim)
    if spatial_dims != ("y", "x"):
        raise ValueError("La validation spatiale attend (time_counter, y, x).")

    template = U.isel({dim: 0}, drop=True)
    if spatial_mask is None:
        spatial_mask = xr.ones_like(template, dtype=bool)
    else:
        try:
            template, spatial_mask = xr.align(
                template, spatial_mask, join="exact", copy=False
            )
        except ValueError as exc:
            raise ValueError(
                "Le masque spatial doit être exactement aligné avec les données."
            ) from exc
        spatial_mask = spatial_mask.astype(bool)

    sigmas = np.asarray(list(filter_sigmas_pixels), dtype=float)
    if sigmas.size == 0 or not np.all(np.isfinite(sigmas)) or np.any(sigmas < 0):
        raise ValueError("Fournir au moins une échelle finie, positive ou nulle.")
    fold_indices = [
        np.asarray(indices, dtype=int)
        for indices in np.array_split(np.arange(n_time), n_folds)
    ]
    all_indices = np.arange(n_time)
    fold_fits = []
    for fold, validation_indices in enumerate(fold_indices):
        training_indices = np.setdiff1d(
            all_indices, validation_indices, assume_unique=True
        )
        training = tuple(
            array.isel({dim: training_indices})
            for array in (U, V, u, v, current_u, current_v)
        )
        common = dict(
            dim=dim,
            min_samples=min_train_samples,
            variance_tol=variance_tol,
            require_metadata=require_metadata,
        )
        if model == "1.1":
            fitted = fit_maeda(*training[:4], **common)
        elif model == "1.2":
            fitted = fit_maeda_with_fixed_current(*training, B=1.0, **common)
        elif model == "1.3":
            fitted = fit_maeda_with_current(*training, **common)
        elif model == "1.4":
            fitted = fit_maeda_with_rotated_fixed_current(
                *training, B=1.0, **common
            )
        else:
            fitted = fit_maeda_with_rotated_current(*training, **common)
        keep = [
            name
            for name in (
                "beta1", "beta2", "B", "gamma1", "gamma2", "fit_valid",
                "current_identifiability",
            )
            if name in fitted
        ]
        fold_fits.append(
            {
                "fold": fold,
                "training": training,
                "validation_indices": validation_indices,
                "fitted": fitted[keep],
            }
        )

    scale_results = []
    for sigma in sigmas:
        prediction_parts = []
        parameter_parts = {name: [] for name in ("beta1", "beta2", "gamma1", "gamma2")}
        identifiability_parts = []
        for fold_fit in fold_fits:
            fold = fold_fit["fold"]
            training = fold_fit["training"]
            fitted = fold_fit["fitted"]
            parameter_mask = spatial_mask & fitted["fit_valid"]
            beta1 = normalized_gaussian_filter(
                fitted["beta1"], sigma, spatial_mask=parameter_mask
            )
            beta2 = normalized_gaussian_filter(
                fitted["beta2"], sigma, spatial_mask=parameter_mask
            )

            if model == "1.1":
                gamma1 = xr.zeros_like(beta1).where(parameter_mask)
                gamma2 = xr.zeros_like(beta2).where(parameter_mask)
            elif model == "1.2":
                gamma1 = xr.ones_like(beta1).where(parameter_mask)
                gamma2 = xr.ones_like(beta2).where(parameter_mask)
            elif model == "1.3":
                gamma1 = normalized_gaussian_filter(
                    fitted["B"], sigma, spatial_mask=parameter_mask
                )
                gamma2 = xr.zeros_like(gamma1).where(parameter_mask)
            else:
                gamma1 = normalized_gaussian_filter(
                    fitted["gamma1"], sigma, spatial_mask=parameter_mask
                )
                gamma2 = normalized_gaussian_filter(
                    fitted["gamma2"], sigma, spatial_mask=parameter_mask
                )
                if model == "1.4":
                    gamma_norm = np.hypot(gamma1, gamma2)
                    gamma1 = (gamma1 / gamma_norm).where(
                        parameter_mask & (gamma_norm > variance_tol)
                    )
                    gamma2 = (gamma2 / gamma_norm).where(
                        parameter_mask & (gamma_norm > variance_tol)
                    )

            alpha1, alpha2 = _profile_case1_intercept(
                *training, beta1, beta2, gamma1, gamma2, dim=dim
            )
            validation = tuple(
                array.isel({dim: fold_fit["validation_indices"]})
                for array in (U, V, u, v, current_u, current_v)
            )
            prediction_parts.append(
                _predict_case1_coefficients(
                    *validation, beta1, beta2, gamma1, gamma2, alpha1, alpha2
                )
            )
            for name, value in (
                ("beta1", beta1), ("beta2", beta2),
                ("gamma1", gamma1), ("gamma2", gamma2),
            ):
                parameter_parts[name].append(value.expand_dims(fold=[fold]))
            identifiability = fitted.get(
                "current_identifiability", xr.full_like(beta1, np.nan)
            )
            identifiability_parts.append(identifiability.expand_dims(fold=[fold]))

        predictions = xr.concat(prediction_parts, dim=dim).sortby(dim)
        valid = (
            _valid_observations(U, V, predictions["U_pred"], predictions["V_pred"])
            & spatial_mask
        )
        n_valid = valid.sum(dim=dim)
        squared_error = (
            ((U - predictions["U_pred"]) ** 2 + (V - predictions["V_pred"]) ** 2)
            .where(valid)
            .sum(dim=dim)
        )
        mean_U = U.where(valid).mean(dim=dim)
        mean_V = V.where(valid).mean(dim=dim)
        total = (((U - mean_U) ** 2 + (V - mean_V) ** 2).where(valid)).sum(dim=dim)
        target_std = np.sqrt(total / (2 * n_valid)).where(n_valid > 0)
        R2 = (1.0 - squared_error / total).where(
            (total > variance_tol) & (target_std >= min_target_std)
        )
        rmse = np.sqrt(squared_error / (2 * n_valid)).where(n_valid > 0)
        
        global_residual = squared_error.sum(skipna=True)
        global_total = total.sum(skipna=True)
        global_count = n_valid.sum(skipna=True)
        
        # Calcul de la métrique global_positif_R2_cv
        positive_mask = (R2 > 0) & R2.notnull()
        global_positive_residual = squared_error.where(positive_mask).sum(skipna=True)
        global_positive_total = total.where(positive_mask).sum(skipna=True)
        global_positif_R2_cv = (1.0 - global_positive_residual / global_positive_total).where(
            global_positive_total > variance_tol, 0.0
        )

        result = xr.Dataset(
            {
                "R2_cv": R2,
                "target_std_cv": target_std,
                "rmse_cv": rmse,
                "n_valid_cv": n_valid,
                "global_R2_cv": (1.0 - global_residual / global_total).where(
                    global_total > variance_tol
                ),
                "global_positif_R2_cv": global_positif_R2_cv,
                "global_rmse_cv": np.sqrt(global_residual / (2 * global_count)).where(
                    global_count > 0
                ),
            }
        )
        stacked = {}
        for name, parts in parameter_parts.items():
            stacked[name] = xr.concat(parts, dim="fold")
            result[f"{name}_fold_mean"] = stacked[name].mean("fold", skipna=True)
            result[f"{name}_fold_std"] = stacked[name].std("fold", skipna=True)
        result["A_fold_mean"], result["theta_cw_fold_mean"], result["theta_cw_fold_circular_std"] = _circular_fold_statistics(
            stacked["beta1"], stacked["beta2"], variance_tol=variance_tol
        )
        result["B_fold_mean"], result["phi_cw_fold_mean"], result["phi_cw_fold_circular_std"] = _circular_fold_statistics(
            stacked["gamma1"], stacked["gamma2"], variance_tol=variance_tol
        )
        result["beta_fold_vector_std"] = np.hypot(
            result["beta1_fold_std"], result["beta2_fold_std"]
        )
        result["gamma_fold_vector_std"] = np.hypot(
            result["gamma1_fold_std"], result["gamma2_fold_std"]
        )
        identifiability = xr.concat(identifiability_parts, dim="fold")
        result["current_identifiability_fold_mean"] = identifiability.mean(
            "fold", skipna=True
        )
        result["current_identifiability_fold_std"] = identifiability.std(
            "fold", skipna=True
        )
        scale_results.append(result.expand_dims(filter_sigma_pixels=[sigma]))

    output = xr.concat(scale_results, dim="filter_sigma_pixels")
    output.attrs.update(
        method="validation croisée bloquée des cas 1 avec paramètres filtrés",
        model=model,
        model_label=model_labels[model],
        vector_basis=vector_basis,
        n_folds=n_folds,
        min_train_samples=min_train_samples,
        variance_tol=variance_tol,
        min_target_std=min_target_std,
        filter_definition="écart-type du noyau gaussien normalisé, en pixels",
        intercept="reprofilé localement sur chaque bloc d'apprentissage",
    )
    return output


def fit_maeda_with_orthogonal_current(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    current_u: xr.DataArray,
    current_v: xr.DataArray,
    *,
    dim: str = "time_counter",
    min_samples: int = 10,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
) -> xr.Dataset:
    """Cas 1 quater : orthogonalise le courant par rapport au vent.

    Pour les anomalies complexes ``w`` du vent et ``c`` du courant, on pose

    ``delta = sum(conj(w) c) / sum(abs(w)**2)``

    puis ``c_perp = c - delta w``. Le modèle ajusté est

    ``glace = A_perp R(theta_perp) vent + B R(phi) c_perp + C``.

    Les deux prédicteurs sont orthogonaux sur la fenêtre d'ajustement. Cette
    écriture est une reparamétrisation exacte du cas 1 ter : elle conserve ses
    prédictions, son R² et les paramètres ``B``/``phi_cw``. En revanche,
    ``A``/``theta_cw`` décrivent la contribution associée au vent après que la
    partie du courant corrélée au vent a été attribuée au vent.
    """
    U, V, u, v, current_u, current_v = _require_same_grid(
        U, V, u, v, current_u, current_v
    )
    if require_metadata:
        vector_basis = assert_compatible_components(
            U, V, u, v, current_u, current_v
        )
    else:
        vector_basis = U.attrs.get("vector_basis", "unchecked")
    if dim not in U.dims:
        raise ValueError(f"Dimension temporelle absente: {dim!r}.")

    valid = _valid_observations(U, V, u, v, current_u, current_v)
    n_valid = valid.sum(dim=dim)

    def centered(array: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
        mean = array.where(valid).mean(dim=dim)
        return array - mean, mean

    Ud, mean_U = centered(U)
    Vd, mean_V = centered(V)
    ud, mean_u = centered(u)
    vd, mean_v = centered(v)
    cud, _ = centered(current_u)
    cvd, _ = centered(current_v)

    wind_ss = ((ud**2 + vd**2).where(valid)).sum(dim=dim)
    current_ss = ((cud**2 + cvd**2).where(valid)).sum(dim=dim)
    cross_real = ((ud * cud + vd * cvd).where(valid)).sum(dim=dim)
    cross_imag = ((ud * cvd - vd * cud).where(valid)).sum(dim=dim)

    projection1 = cross_real / wind_ss
    projection2 = cross_imag / wind_ss
    current_u_perp = cud - projection1 * ud + projection2 * vd
    current_v_perp = cvd - projection2 * ud - projection1 * vd
    current_u_perp = current_u_perp.transpose(*U.dims)
    current_v_perp = current_v_perp.transpose(*V.dims)

    current_independent_ss = (
        (current_u_perp**2 + current_v_perp**2).where(valid)
    ).sum(dim=dim)
    current_identifiability = (
        current_independent_ss / current_ss
    ).where(current_ss > variance_tol).clip(min=0.0, max=1.0)
    fit_valid = (
        (n_valid >= min_samples)
        & (wind_ss > variance_tol)
        & (current_independent_ss > variance_tol)
    )

    beta1 = (
        ((Ud * ud + Vd * vd).where(valid)).sum(dim=dim) / wind_ss
    ).where(fit_valid)
    beta2 = (
        ((Vd * ud - Ud * vd).where(valid)).sum(dim=dim) / wind_ss
    ).where(fit_valid)
    gamma1 = (
        ((Ud * current_u_perp + Vd * current_v_perp).where(valid)).sum(dim=dim)
        / current_independent_ss
    ).where(fit_valid)
    gamma2 = (
        ((Vd * current_u_perp - Ud * current_v_perp).where(valid)).sum(dim=dim)
        / current_independent_ss
    ).where(fit_valid)

    alpha1 = mean_U - beta1 * mean_u + beta2 * mean_v
    alpha2 = mean_V - beta2 * mean_u - beta1 * mean_v
    U_pred = (
        beta1 * u - beta2 * v
        + gamma1 * current_u_perp - gamma2 * current_v_perp + alpha1
    ).transpose(*U.dims)
    V_pred = (
        beta2 * u + beta1 * v
        + gamma2 * current_u_perp + gamma1 * current_v_perp + alpha2
    ).transpose(*V.dims)
    R2 = _vector_r2(
        U, V, U_pred, V_pred, valid, dim=dim, variance_tol=variance_tol
    ).where(fit_valid)

    orthogonality_dot = (
        (ud * current_u_perp + vd * current_v_perp).where(valid)
    ).sum(dim=dim)
    orthogonality_cross = (
        (ud * current_v_perp - vd * current_u_perp).where(valid)
    ).sum(dim=dim)

    result = xr.Dataset(
        {
            "beta1": beta1,
            "beta2": beta2,
            "A": np.hypot(beta1, beta2),
            "theta_cw": -np.rad2deg(np.arctan2(beta2, beta1)),
            "gamma1": gamma1,
            "gamma2": gamma2,
            "B": np.hypot(gamma1, gamma2),
            "phi_cw": -np.rad2deg(np.arctan2(gamma2, gamma1)),
            "current_projection1": projection1.where(wind_ss > variance_tol),
            "current_projection2": projection2.where(wind_ss > variance_tol),
            "current_u_perp": current_u_perp,
            "current_v_perp": current_v_perp,
            "orthogonality_dot": orthogonality_dot,
            "orthogonality_cross": orthogonality_cross,
            "alpha1": alpha1,
            "alpha2": alpha2,
            "U_pred": U_pred,
            "V_pred": V_pred,
            "R2": R2,
            "n_valid": n_valid,
            "fit_valid": fit_valid,
            "current_ss": current_ss,
            "current_independent_ss": current_independent_ss,
            "current_identifiability": current_identifiability,
        }
    )
    result["A"].attrs.update(
        long_name="facteur d'amplitude du vent dans la base orthogonalisée", units="1"
    )
    result["theta_cw"].attrs.update(
        long_name="angle horaire du vent dans la base orthogonalisée", units="degree"
    )
    result["B"].attrs.update(
        long_name="facteur d'amplitude du courant indépendant du vent", units="1"
    )
    result["phi_cw"].attrs.update(
        long_name="angle horaire du courant indépendant vers la glace", units="degree"
    )
    result["current_u_perp"].attrs.update(
        long_name="anomalie zonale du courant orthogonale au vent", units="m s-1"
    )
    result["current_v_perp"].attrs.update(
        long_name="anomalie méridienne du courant orthogonale au vent", units="m s-1"
    )
    result["current_independent_ss"].attrs.update(
        long_name="énergie du courant indépendante du vent", units="m2 s-2"
    )
    result["current_identifiability"].attrs.update(
        long_name="fraction du courant indépendante du vent", units="1"
    )
    result.attrs.update(
        method="moindres carrés mensuels avec courant orthogonalisé au vent",
        equation=(
            "glace = A_perp R(theta_perp) vent + "
            "B R(phi_cw) courant_perp + C"
        ),
        equivalence="reparamétrisation exacte du cas 1 ter",
        vector_basis=vector_basis,
        angle_convention="angle positif dans le sens horaire",
        min_samples=min_samples,
        variance_tol=variance_tol,
    )
    return result


def _clockwise_angle(
    U: xr.DataArray, V: xr.DataArray, u: xr.DataArray, v: xr.DataArray
) -> xr.DataArray:
    dot = U * u + V * v
    clockwise_cross = U * v - V * u
    return np.rad2deg(np.arctan2(clockwise_cross, dot))


def _clockwise_rotate(
    u: xr.DataArray, v: xr.DataArray, A: xr.DataArray, theta_cw: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    theta = np.deg2rad(theta_cw)
    U = (A * (np.cos(theta) * u + np.sin(theta) * v)).transpose(*u.dims)
    V = (A * (-np.sin(theta) * u + np.cos(theta) * v)).transpose(*v.dims)
    return U, V


def _circular_mean_degrees(
    angle: xr.DataArray, valid: xr.DataArray, dim: str
) -> xr.DataArray:
    radians = np.deg2rad(angle)
    mean_sin = np.sin(radians).where(valid).mean(dim=dim)
    mean_cos = np.cos(radians).where(valid).mean(dim=dim)
    return np.rad2deg(np.arctan2(mean_sin, mean_cos))


def fit_instantaneous_ratio(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    current_u: xr.DataArray | None = None,
    current_v: xr.DataArray | None = None,
    dim: str = "time_counter",
    min_samples: int = 10,
    min_wind_speed: float = 1e-3,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
) -> xr.Dataset:
    """Cas 2 : rapports instantanés puis modèle mensuel moyen cohérent.

    ``R2`` évalue le modèle construit avec ``A_mean`` et ``theta_cw_mean``.
    La reconstruction instantanée, tautologique, est conservée pour tester les
    conventions de signe mais n'est pas utilisée comme score scientifique.
    """
    arrays: list[xr.DataArray] = [U, V, u, v]
    if (current_u is None) != (current_v is None):
        raise ValueError("Les deux composantes du courant doivent être fournies ensemble.")
    if current_u is not None and current_v is not None:
        arrays.extend([current_u, current_v])
    aligned = _require_same_grid(*arrays)
    U, V, u, v = aligned[:4]
    if require_metadata:
        vector_basis = assert_compatible_components(*aligned)
    else:
        vector_basis = U.attrs.get("vector_basis", "unchecked")

    if current_u is None:
        current_u = xr.zeros_like(U)
        current_v = xr.zeros_like(V)
    else:
        current_u, current_v = aligned[4:]

    U_residual, V_residual = U - current_u, V - current_v
    wind_speed = np.hypot(u, v)
    valid = _valid_observations(*aligned) & (wind_speed >= min_wind_speed)
    n_valid = valid.sum(dim=dim)
    A_inst = (np.hypot(U_residual, V_residual) / wind_speed).where(valid)
    theta_inst = _clockwise_angle(U_residual, V_residual, u, v).where(valid)
    A_mean = A_inst.mean(dim=dim).where(n_valid >= min_samples)
    theta_mean = _circular_mean_degrees(theta_inst, valid, dim).where(
        n_valid >= min_samples
    )

    U_residual_pred, V_residual_pred = _clockwise_rotate(u, v, A_mean, theta_mean)
    U_pred = U_residual_pred + current_u
    V_pred = V_residual_pred + current_v
    U_exact, V_exact = _clockwise_rotate(u, v, A_inst, theta_inst)
    R2 = _vector_r2(
        U, V, U_pred, V_pred, valid, dim=dim, variance_tol=variance_tol
    )
    return xr.Dataset(
        {
            "A_instantaneous": A_inst,
            "theta_cw_instantaneous": theta_inst,
            "A_mean": A_mean,
            "theta_cw_mean": theta_mean,
            "U_pred": U_pred,
            "V_pred": V_pred,
            "U_residual_exact": U_exact,
            "V_residual_exact": V_exact,
            "R2": R2,
            "n_valid": n_valid,
        },
        attrs={
            "method": "rapports instantanés avec paramètres moyens mensuels",
            "vector_basis": vector_basis,
            "angle_convention": "angle positif dans le sens horaire du vent vers la glace",
        },
    )


def fit_successive_differences(
    U: xr.DataArray,
    V: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    dim: str = "time_counter",
    min_samples: int = 10,
    min_wind_difference: float = 1e-3,
    variance_tol: float = 1e-12,
    require_metadata: bool = True,
) -> xr.Dataset:
    """Cas 3 : ajuste les incréments et reconstruit les niveaux sans ambiguïté."""
    U, V, u, v = _require_same_grid(U, V, u, v)
    if require_metadata:
        assert_compatible_components(U, V, u, v)
    dU, dV = U.diff(dim), V.diff(dim)
    du, dv = u.diff(dim), v.diff(dim)
    increment_fit = fit_instantaneous_ratio(
        dU,
        dV,
        du,
        dv,
        dim=dim,
        min_samples=min_samples,
        min_wind_speed=min_wind_difference,
        variance_tol=variance_tol,
        # Les différences xarray perdent les attributs, mais les niveaux ont
        # déjà été validés juste au-dessus.
        require_metadata=False,
    )
    dU_pred, dV_pred = increment_fit["U_pred"], increment_fit["V_pred"]

    zero_U = xr.zeros_like(U.isel({dim: 0})).expand_dims(
        {dim: [U[dim].values[0]]}
    )
    zero_V = xr.zeros_like(V.isel({dim: 0})).expand_dims(
        {dim: [V[dim].values[0]]}
    )
    cumulative_U = xr.concat([zero_U, dU_pred], dim=dim).cumsum(dim)
    cumulative_V = xr.concat([zero_V, dV_pred], dim=dim).cumsum(dim)
    cumulative_U = cumulative_U.assign_coords({dim: U[dim]})
    cumulative_V = cumulative_V.assign_coords({dim: V[dim]})
    U_pred = (U.isel({dim: 0}) + cumulative_U).transpose(*U.dims)
    V_pred = (V.isel({dim: 0}) + cumulative_V).transpose(*V.dims)
    valid_levels = _valid_observations(U, V, U_pred, V_pred)
    R2_levels = _vector_r2(
        U, V, U_pred, V_pred, valid_levels, dim=dim, variance_tol=variance_tol
    )

    return xr.Dataset(
        {
            "delta_U": dU,
            "delta_V": dV,
            "delta_u": du,
            "delta_v": dv,
            "A_instantaneous": increment_fit["A_instantaneous"],
            "theta_cw_instantaneous": increment_fit["theta_cw_instantaneous"],
            "A_mean": increment_fit["A_mean"],
            "theta_cw_mean": increment_fit["theta_cw_mean"],
            "delta_U_pred": dU_pred,
            "delta_V_pred": dV_pred,
            "U_pred": U_pred,
            "V_pred": V_pred,
            "R2_increments": increment_fit["R2"],
            "R2_levels": R2_levels,
            "n_valid": increment_fit["n_valid"],
        },
        attrs={
            "method": "différences successives avec niveaux reconstruits",
            "vector_basis": U.attrs.get("vector_basis", "unchecked"),
            "angle_convention": "angle positif dans le sens horaire du vent vers la glace",
        },
    )


def validate_analysis_inputs(
    arrays: Iterable[xr.DataArray], *, dim: str = "time_counter"
) -> None:
    """Validation exécutable à appeler juste avant les trois ajustements."""
    arrays = tuple(arrays)
    if len(arrays) < 4:
        raise ValueError("Au moins quatre composantes sont attendues.")
    _require_same_grid(*arrays)
    assert_compatible_components(*arrays)
    if dim not in arrays[0].dims:
        raise ValueError(f"Dimension temporelle absente: {dim!r}.")
    if arrays[0].sizes[dim] < 2:
        raise ValueError("Au moins deux dates sont nécessaires.")


def _surface_field(field: xr.DataArray) -> xr.DataArray:
    """Sélectionne la surface d'un champ de grille en conservant (y, x)."""
    for dim in tuple(field.dims):
        if dim not in ("y", "x"):
            field = field.isel({dim: 0}, drop=True)
    return field


def _target_indices(
    size: int, start: int, stop: int | None, stride: int
) -> np.ndarray:
    """Construit des indices intérieurs sans autoriser une sélection vide."""
    if stride < 1:
        raise ValueError("stride doit être supérieur ou égal à 1.")
    stop = size if stop is None else min(stop, size)
    start = max(1, start)
    indices = np.arange(start, stop, stride, dtype=int)
    if indices.size == 0:
        raise ValueError("La sélection spatiale ne contient aucun point.")
    return indices


def _assign_target_coords(
    field: xr.DataArray, y_indices: np.ndarray, x_indices: np.ndarray
) -> xr.DataArray:
    return field.assign_coords(y=y_indices, x=x_indices)


def _sample_t(
    field: xr.DataArray, y_indices: np.ndarray, x_indices: np.ndarray
) -> xr.DataArray:
    """Sous-échantillonne un champ déjà défini au point T."""
    sampled = field.isel(y=y_indices, x=x_indices)
    return _assign_target_coords(sampled, y_indices, x_indices)


def _sample_cgrid_to_t(
    u: xr.DataArray,
    v: xr.DataArray,
    y_indices: np.ndarray,
    x_indices: np.ndarray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Colocalise avec le voisin natif, puis sous-échantillonne vers T."""
    u_right = _assign_target_coords(
        u.isel(y=y_indices, x=x_indices), y_indices, x_indices
    )
    u_left = _assign_target_coords(
        u.isel(y=y_indices, x=x_indices - 1), y_indices, x_indices
    )
    v_top = _assign_target_coords(
        v.isel(y=y_indices, x=x_indices), y_indices, x_indices
    )
    v_bottom = _assign_target_coords(
        v.isel(y=y_indices - 1, x=x_indices), y_indices, x_indices
    )
    return 0.5 * (u_right + u_left), 0.5 * (v_top + v_bottom)


def _daily(
    field: xr.DataArray, start: pd.Timestamp, end: pd.Timestamp
) -> xr.DataArray:
    selected = field.sel(time_counter=slice(start, end))
    return selected.resample(time_counter="1D").mean()


def prepare_month(
    config: object, month: int, current : str = "uos"         # chloé ajout de l'option courants geostrophiques 
) -> tuple[list[xr.DataArray], xr.DataArray, xr.Dataset, float]:
    """Prépare un mois NANUK12/ERA5 pour les expériences du cas 1.

    ``config`` doit fournir ``year``, ``stride``, ``y_start``, ``y_stop``,
    ``x_start``, ``x_stop``, ``min_ice_concentration``,
    ``min_ice_day_fraction``, ``wind_dir``, ``ice_dir``, ``current_dir`` et
    ``mesh_file``. La colocalisation C-grid vers T est effectuée avant le
    sous-échantillonnage pour toujours utiliser les voisins natifs.

    Retourne les six champs chargés ``[U, V, u, v, current_u, current_v]``,
    le masque glace–océan, la longitude/latitude échantillonnée et le pas
    spatial moyen de la grille analysée en kilomètres.
    """
    year = int(config.year)
    month = int(month)
    if not 1 <= month <= 12:
        raise ValueError("month doit être compris entre 1 et 12.")
    stride = int(config.stride)
    if stride < 1:
        raise ValueError("stride doit être supérieur ou égal à 1.")

    start = pd.Timestamp(year, month, 1)
    month_end = start + pd.offsets.MonthEnd(1)
    end = month_end + pd.Timedelta(hours=23, minutes=59)
    period = f"{start:%Y%m%d}_{month_end:%Y%m%d}"
    wind_dir = Path(config.wind_dir)
    ice_dir = Path(config.ice_dir)
    current_dir = Path(config.current_dir)
    mesh_file = Path(config.mesh_file)
    ice_file = ice_dir / f"NANUK12-CPL00_3h_{period}_icemod.nc4"
    current_geostr_file = current_dir / f"NANUK12-CPL00_1d_{period}_gridT.nc4" # chloé
    current_u_file = current_dir / f"NANUK12-CPL00_1d_{period}_gridU.nc4"
    current_v_file = current_dir / f"NANUK12-CPL00_1d_{period}_gridV.nc4"
    wind_u_file = wind_dir / f"u10_ERA5-NANUK12_gridT_y{year}_moyenne3h.nc"
    wind_v_file = wind_dir / f"v10_ERA5-NANUK12_gridT_y{year}_moyenne3h.nc"

    required = (
        ice_file, current_geostr_file, current_u_file, current_v_file,
        wind_u_file, wind_v_file, mesh_file,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Fichiers absents:\n" + "\n".join(missing))

    with ExitStack() as stack:
        mesh = stack.enter_context(xr.open_dataset(mesh_file))
        ice = stack.enter_context(xr.open_dataset(ice_file))
        wind_u = stack.enter_context(xr.open_dataset(wind_u_file))
        wind_v = stack.enter_context(xr.open_dataset(wind_v_file))
        current_u = stack.enter_context(xr.open_dataset(current_u_file))
        current_v = stack.enter_context(xr.open_dataset(current_v_file))
        current_geo = stack.enter_context(xr.open_dataset(current_geostr_file))   # chloé

        mesh_lon = mesh["glamt"].squeeze(drop=True) # chloé
        mesh_lat = mesh["gphit"].squeeze(drop=True)
        cosalpha, sinalpha = grid_orientation_from_lonlat(mesh_lon, mesh_lat)


        y_indices = _target_indices(
            mesh.sizes["y"], config.y_start, config.y_stop, stride
        )
        x_indices = _target_indices(
            mesh.sizes["x"], config.x_start, config.x_stop, stride
        )

        U, V = _sample_cgrid_to_t(
            ice["u_ice-u"], ice["v_ice-v"], y_indices, x_indices
        )
        U, V = _daily(U, start, end), _daily(V, start, end)
        u = _daily(_sample_t(wind_u["u10"], y_indices, x_indices), start, end)
        v = _daily(_sample_t(wind_v["v10"], y_indices, x_indices), start, end)

        if current == "geostrophic":  # chloé
            cu, cv = geostrophic_current_from_ssh(current_geo["zos"], mesh_lat, mesh["e1t"].squeeze(drop=True), mesh["e2t"].squeeze(drop=True), cosalpha, sinalpha)
            cu = _sample_t(cu, y_indices, x_indices)
            cv =_sample_t(cv, y_indices, x_indices)
        elif current == "uos":  
            cu, cv = _sample_cgrid_to_t(
                current_u["uos"], current_v["vos"], y_indices, x_indices
            )
        else:
            raise ValueError("Option de courant inconnue. Choisir 'geostrophic' ou 'uos'.")
        cu, cv = _daily(cu, start, end), _daily(cv, start, end)

        concentration_name = "siconc-t" if "siconc-t" in ice else "sithic-f"
        concentration = _daily(
            _sample_t(ice[concentration_name], y_indices, x_indices), start, end
        )
        if concentration_name == "siconc-t":
            ice_presence = concentration >= float(config.min_ice_concentration)
        else:
            ice_presence = concentration > 0
        ice_mask = (
            ice_presence.mean("time_counter")
            >= float(config.min_ice_day_fraction)
        )

        fields = list(xr.align(U, V, u, v, cu, cv, join="inner", copy=False))
        fields = [field.load() for field in fields]
        fields[0], fields[1] = mark_vector_basis_t(
            fields[0], fields[1], basis="nanuk_grid_ij"
        )
        fields[2], fields[3] = mark_vector_basis_t(
            fields[2], fields[3], basis="nanuk_grid_ij"
        )
        fields[4], fields[5] = mark_vector_basis_t(
            fields[4], fields[5], basis="nanuk_grid_ij"
        )
        validate_analysis_inputs(fields)

        tmask = _sample_t(_surface_field(mesh["tmask"]), y_indices, x_indices)
        spatial_mask = (tmask.astype(bool) & ice_mask).load()
        e1t = _sample_t(_surface_field(mesh["e1t"]), y_indices, x_indices)
        e2t = _sample_t(_surface_field(mesh["e2t"]), y_indices, x_indices)
        native_spacing_km = float(
            0.5
            * (e1t.where(spatial_mask).mean() + e2t.where(spatial_mask).mean())
            / 1000.0
        )
        if not np.isfinite(native_spacing_km):
            raise ValueError("Impossible d'estimer le pas spatial sur le masque.")
        sampled_spacing_km = native_spacing_km * stride
        geography = xr.Dataset(
            {
                "longitude": _sample_t(
                    _surface_field(mesh["glamt"]), y_indices, x_indices
                ).load(),
                "latitude": _sample_t(
                    _surface_field(mesh["gphit"]), y_indices, x_indices
                ).load(),
            }
        )

    return fields, spatial_mask, geography, sampled_spacing_km


