"""
Example: Delta_PPD with and without point-mass (PM) marginalisation, for the Y6 key-paper 3x2pt IS chains.

The likelihood marginalises analytically over one PM amplitude per lens bin (MacCrann et al. 2020); passing
pm_sigcrit_inv to do_ppd applies the same marginalisation to the PPD (sigma_a -> infinity limit, by projecting
the PM templates out of the data, theory DVs and covariance; see the "Point-mass (PM) marginalisation" section
of ppd_calc_utils.py).

Sigma_crit^-1 for the templates: pass the values your likelihood used. The KP IS chains do not store them, so
this example takes the median of the sigma_crit_inv columns of an IS chain that does (the extension w0waCDM
chain with lens bin 2, same data vector and n(z)); the KP likelihood computed them at a fixed fiducial
cosmology, so expect small differences when using those instead.

Reference values (J. Prat, Dec 2026; Nprobsamples = 15000, tf seed 1234; 95% sampling interval ~0.001-0.005):
    run                         plain    PM-marginalised
    KP LCDM 3x2pt, with bin 2   0.008    0.037
    KP LCDM 3x2pt, no bin 2     0.057    0.085
    KP wCDM 3x2pt, with bin 2   0.007    0.032
    KP wCDM 3x2pt, no bin 2     0.055    0.106
"""
import os

import ppd_calc_utils as ppd

#============================================================
def main():
    # update these paths to match your setup
    fitsdir = '/myworkspace/data_vectors'
    scutdir = '/myworkspace/scale_cuts'
    ischaindir = '/global/cfs/cdirs/des/y6-modeling/chains/data/linear/is_chains'
    outdir = '/myworkspace/ppd_output'
    # an IS chain with sigma_crit_inv_lens_source columns, for the PM templates
    sigcrit_chain = '/global/cfs/cdirs/des/jprat/Y6/ppd_w0wa/is_output/is_nocuts_w0wa_b2.txt'

    usecorrs = ['xip', 'xim', 'gammat', 'wtheta']
    runs = {  # IS chain base: (label, fits file, scale-cut ini)
        'fiducial32pt_lin_lcdm_DV0723_R0723': ('KP LCDM 3x2pt, with lens bin 2',
            '3x2pt_2025-07-28-20h_UNBLINDED_wmask.fits', 'y6-dv6-scales-ml6-3x2pt_9_6_TATT_chi2_5.00.ini'),
        '32pt_wolensbin2_lin_lcdm_DV0723_R0723': ('KP LCDM 3x2pt, without lens bin 2',
            '3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits', 'y6-dv6-scales-ml6-3x2pt_9_6_TATT_chi2_5.00_nob2.ini'),
        'fiducial32pt_lin_wcdm_DV0723_R0723': ('KP wCDM 3x2pt, with lens bin 2',
            '3x2pt_2025-07-28-20h_UNBLINDED_wmask.fits', 'y6-dv6-scales-ml6-3x2pt_9_6_TATT_chi2_5.00.ini'),
        'fiducial32pt_wolensbin2_lin_wcdm_DV0723_R0723': ('KP wCDM 3x2pt, without lens bin 2',
            '3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits', 'y6-dv6-scales-ml6-3x2pt_9_6_TATT_chi2_5.00_nob2.ini'),
    }

    sigcrit_inv = ppd.sigcrit_inv_from_chain(sigcrit_chain)    # {(lens, source): median Sigma_crit^-1}

    for base, (label, fitsname, scutname) in runs.items():
        chainfile = os.path.join(ischaindir, 'is_{}.txt'.format(base))
        fitsfile = os.path.join(fitsdir, fitsname)
        scutini = os.path.join(scutdir, scutname)
        for pm in (False, True):
            if ppd.HAVETF:
                ppd.tf.random.set_seed(1234)
            tag = '-pm' if pm else ''
            ppd.do_ppd(chainfile, fitsfile, usecorrs, scutini,
                       outfbase=os.path.join(outdir, 'ppd-gof{}_{}'.format(tag, base)),
                       legtitle=label + (', PM-marginalised' if pm else ''),
                       Nprobsamples=15000,
                       pm_sigcrit_inv=sigcrit_inv if pm else None)


if __name__ == '__main__':
    main()
