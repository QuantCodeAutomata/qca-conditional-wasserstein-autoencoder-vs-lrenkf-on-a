#!/usr/bin/env python
"""Master script to run all three experiments."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time


def main():
    results = {}

    print('=' * 60)
    print('Running Experiment 1: Nonlinear Manifold')
    print('=' * 60)
    t0 = time.time()
    try:
        import exp.exp1_manifold as e1
        r1_fig = e1.run_figure_experiment(d_U=3, seed=0)
        r1_tab = e1.run_table_experiment()
        results['exp1'] = {'figure': r1_fig, 'table': r1_tab}
        print(f'Exp1 done in {time.time()-t0:.1f}s')
    except Exception as ex:
        print(f'Exp1 failed: {ex}')
        results['exp1'] = {'error': str(ex)}

    print('=' * 60)
    print('Running Experiment 2: Spherical Posterior')
    print('=' * 60)
    t0 = time.time()
    try:
        import exp.exp2_spherical as e2
        r2 = e2.run_spherical_experiment(seed=0)
        results['exp2'] = r2
        print(f'Exp2 done in {time.time()-t0:.1f}s')
    except Exception as ex:
        print(f'Exp2 failed: {ex}')
        results['exp2'] = {'error': str(ex)}

    print('=' * 60)
    print('Running Experiment 3: Flow Field Reconstruction')
    print('=' * 60)
    t0 = time.time()
    try:
        import exp.exp3_flow as e3
        r3_fig = e3.run_figure_experiment_flow(seed=0)
        r3_tab = e3.run_table_experiment_flow()
        results['exp3'] = {'figure': r3_fig, 'table': r3_tab}
        print(f'Exp3 done in {time.time()-t0:.1f}s')
    except Exception as ex:
        print(f'Exp3 failed: {ex}')
        results['exp3'] = {'error': str(ex)}

    print('\n' + '=' * 60)
    print('ALL EXPERIMENTS COMPLETE')
    print('=' * 60)
    print('Results saved to results/ directory')
    return results


if __name__ == '__main__':
    main()
