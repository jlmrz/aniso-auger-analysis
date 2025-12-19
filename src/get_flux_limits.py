import numpy as np
from typing import Callable
from .sampling import simulation

CONFIDENCE_THR = {
    '1sigma': 0.6827 + (1 - 0.6827) / 2,
    '2sigma': 0.9545 + (1 - 0.9545) / 2,
    '3sigma': 0.9973 + (1 - 0.9973) / 2,
}
BETA = 0.05


def limit_flux(
        gen, xi_observed, config, model, mode='min_flux', 
        sample_based: bool = True
    ) -> dict[str, float]:

    assert mode in ('min_flux', 'max_flux')

    if not sample_based:
        assert xi_observed.shape == (1,)

    sample_iso = simulation(gen=gen, f_src=0., config=config.data)
    xi_iso = model.predict(sample_iso, verbose=0)

    right = (
        ((np.mean(xi_iso.flatten()) < xi_observed.mean()) & (mode == 'min_flux'))
          | ((np.mean(xi_iso.flatten()) > xi_observed.mean()) & (mode == 'max_flux'))
    )
    if right:
        thr_obs = np.quantile(xi_observed, BETA)
    else:
        thr_obs = np.quantile(xi_observed, 1 - BETA)

    def threshold_distance_sample(f_src: float, confidence: float):
        c = simulation(gen=gen, f_src=f_src, config=config.data)
        xi_sim = model.predict(c, verbose=0).flatten()
        thr = np.quantile(xi_sim, confidence)
        return thr_obs - thr

    def threshold_distance_point(f_src: float, confidence: float):
        c = simulation(gen=gen, f_src=f_src, config=config.data)
        xi_sim = model.predict(c, verbose=0).flatten()
        thr = np.quantile(xi_sim, confidence)
        return xi_observed[0] - thr

    threshold_distance = threshold_distance_sample if sample_based else threshold_distance_point
    results = {}

    print('Finding the optimal threshold...')
    for sigma, confidence in CONFIDENCE_THR.items():
        if mode == 'max_flux':
            confidence = 1 - confidence

        f_opt = optimize_bisect(threshold_distance, confidence=confidence, a=0., b=0.5, epsilon=1e-3)
        
        if f_opt is not None:
            print('Confidence:', sigma, '\n\talpha=', confidence, '\n\tbeta=', BETA, '\n\tf_src=', f_opt)
        else:
            print(
                'No solution has been found. Probably insignificant results. ' \
                '\nPlease check distributions manually.'\
                '\nFurther search is meaningless.'
            )
            break
        results[sigma] = f_opt

    return results


def optimize_bisect(
        func: Callable, 
        a: float, b: float, 
        epsilon: float = 1e-3, stop_crit: int = 50,
        verbose: bool = False, **kwargs
    ) -> float:
    """
    Bisection method is used in order to save time on sampling 
        and making predictions.
    """
    fa = func(a, **kwargs)
    fb = func(b, **kwargs)

    if fa * fb >= 0:
        print(f"The function does not change sign over a given interval. f_a={fa:.3f}, f_b={fb:.3f}")
        return None

    stop = 0
    while (b - a) >= epsilon and stop < stop_crit:
        if verbose:
            print(f'Step {stop + 1}', f'\n\txi_b={fb:.3f}, xi_a={fa:.3f}, delta={(a - b):.3f}')
        c = (a + b) / 2

        fc = func(c, **kwargs)
        if fc == 0:
            return c

        elif fc * fa < 0:
            b = c
        else:
            a = c
            fa = func(a, **kwargs)

        stop += 1

    return (a + b) / 2



