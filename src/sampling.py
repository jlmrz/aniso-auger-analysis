import pandas as pd
import numpy as np

from tqdm import tqdm
from astropy.coordinates import SkyCoord
from astropy import units as u
from omegaconf import DictConfig

from ml_cr_aniso.src.generators import SampleGeneratorKeras as SampleGenerator
from ml_cr_aniso.src.generators.utils import f_sampler

lnE_CI = 0.08


def _sample_observed_map(
        uhecr: pd.DataFrame, Neecr: int, Emin: float,
        replace_events: bool = False,
        energy_uncert: bool = False,
) -> np.ndarray:
    """
    :param data: DataFrame with columns ['E[EeV]', 'alpha[deg]', 'delta[deg]']
    :param Emin: Emin[EeV]
    :param energy_uncert: if True, add random noise to lnE, eps ~ N(0, lnE_CI)
    :param replace_events: if True, form sample of events with replacement
    :return:
        coordinates [1, Neecr, 4] - single sample
    """
    # Function is not efficient; however, it's enough for our needs
    c = SkyCoord(
        ra=uhecr['alpha[deg]'].values * u.degree,
        dec=uhecr['delta[deg]'].values * u.degree,
        frame='icrs'
    )
    xyz = np.array(c.galactic.cartesian.xyz).transpose()
    x4 = uhecr['E[EeV]'].values

    if energy_uncert:
        x4 = np.log(x4) + np.random.randn(len(x4)) * lnE_CI
        x4 = np.exp(x4)

    coordinates = np.hstack((xyz, x4.reshape((-1, 1))))  # x,y,z, E
    coordinates[:, -1] = 1000 / (x4 * x4)  # x,y,z, 1000(E/EeV)^-2

    idcs = x4 >= Emin

    if len(coordinates[idcs]) > Neecr:
        sample = np.random.choice(len(coordinates[idcs]), size=Neecr, replace=True)
        coordinates = coordinates[idcs][sample]

    elif len(coordinates[idcs]) < Neecr:
        coordinates = _sample_observed_map(uhecr, Neecr, Emin, replace_events, energy_uncert).squeeze()
    else:
        coordinates = coordinates[idcs]

    if replace_events:
        sample = np.random.choice(len(coordinates), size=len(coordinates), replace=True)
        return coordinates[sample][None, :]

    else:
        return coordinates[None, :]


def bootstrap_observed(uhecr: pd.DataFrame, n: int, verbose=False, **kwargs) -> np.ndarray:
    """
    :return:
        coordinates [n, Neecr, 4] - n samples
    """
    c = []
    sample_range = tqdm(range(n), desc='Bootstrap observed') if verbose else range(n)
    for _ in sample_range:
        c.append(_sample_observed_map(uhecr, **kwargs))
    return np.array(c).reshape(n, kwargs['Neecr'], 4)


def simulation(
        gen: SampleGenerator, f_src: float, config: DictConfig, verbose=False
) -> np.ndarray:
    """
    Sampling simulated maps with given f_src.
    """
    config.f_src = f_src
    gen.sampler = f_sampler(config)

    crds = []
    batch_range = tqdm(range(len(gen)), desc=f'Sampling events for f_src {f_src:.2f}') if verbose else range(len(gen))
    for batch in batch_range:
        c, f = gen[batch]
        if f[1] != 0:
            ids = np.where(f != 0)
            c = c[ids]
        crds.append(c)

    crds = np.concatenate(crds)
    return crds

