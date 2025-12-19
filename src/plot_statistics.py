import numpy as np
import matplotlib.pyplot as plt

from omegaconf import DictConfig
import seaborn as sns

import scienceplots
plt.style.use(['science'])

plt_params = dict(
    line_kws={'linestyle': 'solid'}, 
    bins=30, 
    element="step", 
    stat='probability', 
    fill=False, 
    alpha=0.8, 
)

def plot_optimal(
        config: DictConfig,
        fopt: float,
        xi_observed: np.ndarray,
        xi_optimal: np.ndarray | None,
        xi_iso: np.ndarray,
        plot_sample: bool = True, 
        xi_replace = None,
        save_path: str = ''
) -> None:
    plt.title(
        f'{config.data.exposure} {config.data.Neecr}. ' + \
        f'{config.data.source_id} {config.mf.train_mf} / val: {config.mf.validation_mf}'
        )

    if xi_optimal is not None:
        sns.histplot(xi_optimal.flatten(), label=f'f_src={fopt:.3f}',**plt_params)
        plt.vlines(
            x=np.median(xi_optimal.flatten()), 
            ymax=0.15, ymin=0., 
            color='blue', 
            label='median'
            )

    sns.histplot(xi_iso.flatten(), label=f'iso', **plt_params)

    if xi_replace is not None:
        sns.histplot(xi_replace.flatten(), label=f'{config.exposure} replace sample', **plt_params)
    if plot_sample:
        sns.histplot(xi_observed.flatten(), label=f'{config.exposure} energy sample', **plt_params)
        plt.vlines(
            x=xi_observed.flatten().mean(), 
            ymax=0.15, ymin=0., color='red',
            label=f'{config.exposure} energy mean'
            )
    else:
        plt.vlines(
            x=xi_observed.flatten(), 
            ymax=0.1, ymin=0., 
            color='red', label=f'{config.exposure}'
            )

    plt.xlabel(r'$\xi$')
    plt.legend(loc='upper left')

    if save_path:
        plt.savefig(
            save_path + f'fopt_{config.data.exposure}_{config.data.source_id}_'
                        f'Neecr{config.data.Neecr}_Emin{config.data.Emin}.pdf'
        )


def plot_minimal(
        config: DictConfig,
        fmin: float,
        confidence: float,
        xi_observed: np.ndarray,
        xi_minimal: np.ndarray,
        plot_sample: bool = True, 
        clevel: str = '', 
        title: str = ' Min',
        save_path: str = '',
):
    plt.title(f'{config.data.exposure} {config.data.Neecr}.' 
              f'{config.mf.train_mf} / val: {config.mf.validation_mf}.'
              + title + r' frac, $\alpha<$' + f'{1-confidence:.3f}. ')
    
    sns.histplot(xi_minimal.flatten(), label=f'f_src={fmin:.3f}', **plt_params)

    if plot_sample:
        sns.histplot(xi_observed.flatten(), label=f'{config.exposure} energy sample', **plt_params)
        plt.vlines(x=xi_observed.flatten().mean(), ymax=0.2, ymin=0., 
                   color='red', label=f'{config.exposure} mean')
    else:
        plt.vlines(x=xi_observed.flatten(), ymax=0.1, ymin=0., 
                   color='red', label=f'{config.exposure} map')

    plt.vlines(
        x=np.quantile(xi_minimal.flatten(), confidence), 
        ymax=0.1, ymin=0., color='k', label=r'$\alpha$'
        )

    plt.legend(loc='upper left')
    if save_path:
        plt.savefig(save_path + title + f'_fr_sample_Neecr{config.data.Neecr}_{config.data.source_id}_{clevel}.pdf')

