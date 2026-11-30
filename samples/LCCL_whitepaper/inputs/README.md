# Optional inputs

Reference data that the analysis overlays when it is here; the runs do not need it.

| file | used by | content |
|---|---|---|
| `paper_sec53_curves.csv` | `pos_plot` in `lib.sh` (`plot_pos.py --paper`) | curves of Liu et al. (2025), Figs. 5-7, digitised |
| `liu2025_fig8_psi.csv` | `gem_plots` in `lib.sh` (`analysis/reconnected_flux.py`) | reconnected flux of Liu et al. (2025), Fig. 8, digitised; columns `code,t_wci,psi_B0di` |

Neither file is part of the repository: both are digitised from a published figure.
