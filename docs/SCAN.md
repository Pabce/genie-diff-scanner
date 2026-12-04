# `genie-diff-scan`: scans from the command line

`genie-diff-scan` evaluates a tune at a grid or list of kinematic points and
writes the same long-form CSV as `xsec_scan` from
[genie-xsec-scan](https://github.com/Pabce/genie-xsec-scan). It is installed with the
package; `python -m genie_diff_scanner.scan` is the same program.

```bash
genie-diff-scan --mode tune --tune GEM21_11a_00_000 --probe 11 --target 1000060120 \
  --observable d2 --diff Eprime,costheta_l \
  --fixed E=0.56 --fixed costheta_l=0.5 --scan Eprime:0.555:0.105:96 \
  --xsec-unit nb --components --output out/c12_e056_th60.csv
```

An `xsec_scan --mode tune` command that uses only shared options runs
unchanged. The scanner's folding and sampling options are not needed here
(see [Differences](#differences-from-xsec_scan)). If you pass them, they are
reported on stderr and recorded in the CSV header, and they have no effect.

## Options

| Option | Meaning |
| --- | --- |
| `--tune NAME` | GENIE tune, e.g. `GEM21_11a_00_000`, `G18_10a_02_11a`, `AR23_20i_00_000` |
| `--probe PDG`, `--target PDG` | probe and target (one nucleus, or a free nucleon `1000010010`/`1000000010`) |
| `--event-generator-list NAME` | GENIE list: `Default`, `EM`, `CC`, `NC`, ... Electrons default to `EM`, everything else to `Default` |
| `--observable d2\|total` | point density in two lepton variables, or total cross section against `E` |
| `--diff VAR1,VAR2` | the two variables of the density (default `Eprime,costheta_l`) |
| `--fixed VAR=VALUE` | repeatable |
| `--scan VAR:MIN:MAX:N` | repeatable; several form a Cartesian product |
| `--points FILE.csv` | points from a CSV whose header names the variables; `--fixed` fills missing columns |
| `--batch-config FILE.ini` | named scans in one process (below) |
| `--xsec-unit cm2\|nb\|ub\|pb` | default `cm2` |
| `--components` | add one row per generator |
| `--strict` | stop at the first point outside phase space instead of writing `status=invalid` |
| `--output FILE.csv` | default: standard output |
| `--param KEY=VALUE` | set a tune parameter (GENIE's XML key, e.g. `QEL-Ma`, `RES-Mv`, `Wcut`); repeatable |
| `--jacobian KEY,KEY,...` | add a column `d/dKEY` to every row: the derivative of that row's value |
| `--convention event\|raw` | `event` (default): the lepton spectrum of GENIE's events; `raw`: plain average over nuclear states |
| `--accuracy A` | target relative accuracy of the nuclear folds (default `1e-3`; `1e-2` is several times faster) |
| `--list-parameters` | print every parameter of the tune for this probe and target, its nominal value, whether it is differentiable and which channels use it ([PARAMETERS.md](PARAMETERS.md) has them for every supported tune) |

Variables, with the scanner's aliases: `E`, `Eprime` (`Ep`, `E'`), `omega`
(`q0`), `Tl`, `Q2`, `W`, `q3` (`absq`, `|q|`), `xB` (`x`), `y`, `costheta_l`
(`costhl`, `ctl`), `theta_l_deg`. A point needs `E` and two others that fix
the lepton: one of `Eprime`, `omega`, `Tl`, `y`, and one of `costheta_l`,
`theta_l_deg`, `Q2`, `W`, `xB`, `q3`; or a pair such as `W,Q2`, `xB,Q2`,
`q3,Q2`. Extra variables are checked for consistency. `W` and `xB` use the
proton mass, as the scanner's total rows do.

The density is `d2sigma/dVAR1 dVAR2` per target nucleus, transformed exactly
from `d2sigma/dEprime dcostheta_l`. As with the scanner, `Eprime,costheta_l`
is per unit cosine: divide by `2*pi` for per steradian.

## Output

The quick-start command of the [README](../README.md#quick-start) writes
(header abbreviated):

```text
# command,genie-diff-scan,--tune,GEM21_11a_00_000,--probe,11,--target,1000060120,...
# tool,genie-diff-scanner 0.1.0
# tune,GEM21_11a_00_000
# event_generator_list,EM
# ...
# convention,event
# accuracy,0.001
# parameters,RES-Mv=0.9
# jacobian,RES-Mv,QEL-EM-XSecScale
# genie_config,/path/to/genie-ref
# genie_commit,b230cbdd6b35bedcd0725cd0962a9ff57d58d695
# ignored_xsec_scan_options,
row_id,component,observable,value,unit,status,message,E,Eprime,Q2,W,omega,q3,xB,y,costheta_l,theta_l_deg,Tl,d/dRES-Mv,d/dQEL-EM-XSecScale
...
20,total,d2,11822.3141734,nb/GeV/1,ok,,1.299,0.999,0.53633106035,0.952358495508,0.3,0.791410803786,0.952692840235,0.230946882217,0.793353340291,37.5,0.99848900105,0.496769930228,10782.1231085
20,QEL-EM,d2,10782.1231085,nb/GeV/1,ok,,1.299,0.999,0.53633106035,0.952358495508,0.3,0.791410803786,0.952692840235,0.230946882217,0.793353340291,37.5,0.99848900105,0,10782.1231085
20,RES-EM,d2,0.141001855808,nb/GeV/1,ok,,1.299,0.999,0.53633106035,0.952358495508,0.3,0.791410803786,0.952692840235,0.230946882217,0.793353340291,37.5,0.99848900105,0.496769930228,0
...
```

Values are per unit cosine (`nb/GeV/1`). The 76 points with two derivative
columns took 2 minutes and 1.3 GB on one CPU. `genie_commit` is read from the
data bundle; if `genie-ref` is a GENIE git checkout instead, it records that
checkout's HEAD, without any uncommitted changes.

The columns and metadata lines are those of `xsec_scan`, with `d/dKEY`
columns appended for `--jacobian`. Batch output adds `batch` and `target`
after `row_id`. A point outside the lepton's physical range is written with
`status=invalid`, `value=0` and the reason in `message`.

## Batch files

The scanner's INI format: `[global]` takes option names without `--`;
`[scan NAME]` sections take `target`, `fixed` and `range` (repeatable) or
`points`. Options on the command line override `[global]`.

```ini
[global]
tune = GEM21_11a_00_000
probe = 11
target = 1000060120
observable = d2
diff = Eprime,costheta_l
xsec-unit = nb
components = true
output = out/c12_fig6.csv

[scan E056_th36]
fixed = E=0.56
fixed = costheta_l=0.809016994375
range = Eprime:0.555:0.155:92
```

The scanner's own `config/c12_fig6_gem21.batch.ini` runs as it is.

## Differences from `xsec_scan`

| | `xsec_scan` | `genie-diff-scan` |
| --- | --- | --- |
| Components | GENIE interactions (`QES:EM:hit=2212:model=...`, one per resonance and struck nucleon) | the tune's generators (`QEL-EM`, `MEC-EM`, `RES-EM`, `DIS-EM`, `QEL-CC`, ...) |
| Nuclear motion for RES, DIS, empirical MEC | `--fold auto` with a fixed number of sampled nuclear states | always folded, by quadrature of the nuclear model's own momentum distribution; `--accuracy` sets the rule |
| Spectrum of RES and DIS on a nucleus | the state average (raw) | GENIE's event convention by default; `--convention raw` gives the scanner's quantity |
| Parameters | GENIE's XML; a change needs an XML overlay in `GXMLPATH` | `--param KEY=VALUE` |
| Derivatives | finite differences of separate runs | `--jacobian KEY,...`, exact (forward-mode autodiff) |
| Observables | `total`, `d1`, `d2`, projections | `total`, `d2` point densities. For bins and flux averages use the Python interface ([PYTHON_API.md](PYTHON_API.md)) |
| Speed | compiled C++ against GENIE, `--jobs` workers | JAX: the first evaluation of each channel compiles (tens of seconds), and later ones reuse it |
| Needs | a GENIE build and ROOT | Python, JAX and the GENIE data bundle (no GENIE or ROOT) |

On the scanner's figure-6 C12 batch (252 points, GEM21_11a,
`--convention raw`), QE and MEC agree with `xsec_scan` to 2e-11. RES and DIS
agree to 0.7% and 3% of their peaks, which is the sampling error of the
scanner's 512-state fold. The comparison script and its record are
`validation/compare_scan_csv.py` and `validation/scan_cli_summary.json`.

## Translating the C12 helper

`reproduce_c12_ee.py` in [genie-xsec-scan](https://github.com/Pabce/genie-xsec-scan) draws the nine C12 settings of
arXiv:2009.07228 figures 6–8. Here the same settings, with the data and a fit,
are in [`examples/fit_c12.py`](../examples/fit_c12.py), which takes
`--panel-set fig6|fig7|fig8|all`.
