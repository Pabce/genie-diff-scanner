#!/usr/bin/env python3
"""Render the saved fit; no physics recalculation or GENIE dependency."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--quality',type=Path,help='Joint-fit dof receipt; defaults to RUN/fit-quality.json');ap.add_argument('--reference-run',type=Path,help='Saved comparison fit on the same points');ap.add_argument('--reference-label',help='Label for the saved comparison');ap.add_argument('--label',help='Label for this fitted prediction');a=ap.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
h=json.loads((a.run/'history.json').read_text());s=json.loads((a.run/'summary.json').read_text())
with np.load(a.run/'predictions.npz') as z:data=z['data'];initial=z['initial'];final=z['final']
names=list(s['parameters']);reference=None
fit_seconds=s['descent_seconds']
if a.reference_run:
 with np.load(a.reference_run/'predictions.npz') as z:
  if not np.array_equal(data,z['data']):raise ValueError('Reference dataset differs')
  reference=z['final']
 reference_history=json.loads((a.reference_run/'history.json').read_text())
 reference_summary=json.loads((a.reference_run/'summary.json').read_text())
quality_path=a.quality or a.run/'fit-quality.json'
if not quality_path.exists():raise FileNotFoundError('Create fit-quality diagnostics with scripts/export_fit_quality.py; do not guess panel dof')
quality=json.loads(quality_path.read_text())
for e in np.unique(data['E_GeV']):
 mask=data['E_GeV']==e;q=quality['spectra'][str(float(e))]
 observed_chi2=float(np.sum(((final[mask].sum(axis=1)-data['xsec_nb_sr_GeV'][mask])/data['error_random_nb_sr_GeV'][mask])**2))
 if q['points']!=int(mask.sum()) or not np.isclose(q['chi2'],observed_chi2,rtol=1e-10,atol=1e-10):raise ValueError('Fit-quality receipt does not match plotted predictions')
global_quality=quality['global']
active_bounds=quality.get('checked_active_bounds',[])+quality.get('checked_active_constraints',[])
dof_note='Local-linear dof conditional on fixed active constraints; random errors' if active_bounds else 'Local-linear dof allocation across shared parameters; random errors'
global_ratio=global_quality['chi2_per_effective_dof']
global_label=(rf'Joint $\chi^2/\nu={global_quality["chi2"]:.1f}/{global_quality["effective_dof"]:.0f}={global_ratio:.3f}$' if global_ratio is not None else 'Joint chi2/dof undefined')
if s.get('native_endpoint_validation','').startswith('failed'):global_label+='\nNumerical diagnostic: GENIE endpoint nonfinite'
conditional_note='\nDof conditional on fixed active constraints' if active_bounds else ''
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
ax.plot([x['step'] for x in h],[x['chi2_per_point'] for x in h],color='#176b8c',lw=2)
if reference is not None:
 ax.plot([x['step'] for x in reference_history],[x['chi2_per_point'] for x in reference_history],color='#9b7055',lw=1.5,ls='--',label=a.reference_label or f'{len(reference_summary["parameters"])} controls')
 ax.lines[0].set_label(a.label or f'{len(names)} controls');ax.legend(loc='center right',bbox_to_anchor=(.99,.32))
ax.scatter([0,h[-1]['step']],[h[0]['chi2_per_point'],h[-1]['chi2_per_point']],color='#176b8c',zorder=3)
ax.set(xlabel='Accepted optimization step',ylabel=r'$\chi^2/N$ (random errors)',title=f'G21 C12: {len(data)} points, {len(names)} free fit controls')
ax.grid(alpha=.2);ax.text(.98,.96,f'{h[0]["chi2_per_point"]:.3f} → {h[-1]["chi2_per_point"]:.3f}\n'+global_label+conditional_note+f'\n{fit_seconds:.2f} s accepted-step work\nSetup and periodic checks separate',transform=ax.transAxes,ha='right',va='top',bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#bbbbbb',alpha=.95))
for event in s.get('stages',[]):
 ax.axvline(event['start_step'],color='#999999',ls=':',lw=.8)
 if event.get('label'):ax.text(event['start_step'],.45,event['label'],transform=ax.get_xaxis_transform(),rotation=90,ha='right',va='center',fontsize=7,color='#666666')
fig.savefig(a.out/'chi2-history.png',dpi=180);fig.savefig(a.out/'chi2-history.pdf');plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
colors=['#2c7bb6','#a76cb1','#df8b20','#439c6d']
for ax,e in zip(axes.flat,np.unique(data['E_GeV'])):
 mask=data['E_GeV']==e;x=data['omega_GeV'][mask]
 ax.errorbar(x,data['xsec_nb_sr_GeV'][mask]/1000,yerr=data['error_random_nb_sr_GeV'][mask]/1000,fmt='.',ms=3,color='#333333',lw=.7,label='Sealock: random errors')
 ax.plot(x,initial[mask].sum(axis=1)/1000,'--',color='#777777',lw=1.5,label='Nominal G21')
 if reference is not None:ax.plot(x,reference[mask].sum(axis=1)/1000,':',color='#9b7055',lw=1.5,label=a.reference_label or f'{len(reference_summary["parameters"])}-control trial')
 ax.plot(x,final[mask].sum(axis=1)/1000,color='#172c44',lw=2,label=a.label or f'After {h[-1]["step"]} steps')
 for j,name in enumerate(['QE','MEC','RES','DIS']):ax.plot(x,final[mask,j]/1000,lw=1,color=colors[j],label=name)
 ax.set(xlabel=r'$\omega$ [GeV]',ylabel=r'$d^2\sigma/(d\Omega\,dE^\prime)$ [$\mu$b/(sr GeV)]',title=f'E = {e:.3f} GeV, θ = 37.5°',ylim=(0,None));ax.grid(alpha=.15)
 q=quality['spectra'][str(float(e))];ratio=q['chi2_per_effective_dof']
 label=(rf'$\chi^2/\nu_{{\rm eff}}={ratio:.3f}$' if ratio is not None else r'$\chi^2/\nu_{\rm eff}$ undefined')
 label+= '\n'+rf'$\chi^2={q["chi2"]:.1f},\quad\nu_{{\rm eff}}={q["effective_dof"]:.2f}$'
 ax.set_ylim(0,ax.get_ylim()[1]*1.16)
 ax.text(.98,.97,label,transform=ax.transAxes,ha='right',va='top',fontsize=8.5,bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#aaaaaa',alpha=.95))
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4 if reference is not None else 7,fontsize=8)
fig.suptitle(global_label+f' | {h[-1]["step"]}-step diagnostic\n'+dof_note,fontsize=11)
fig.savefig(a.out/'four-spectra.png',dpi=180);fig.savefig(a.out/'four-spectra.pdf');plt.close(fig)
rows=(len(names)+3)//4
fig,axes=plt.subplots(rows,4,figsize=(12,2.6*rows),layout='constrained',squeeze=False)
labels={'DIS-EM-XSecScale':'DIS scale','NRB-EM-XSecScale':'NRB scale','RES-EM-XSecScale':'RES scale','RES-Mv':'RES Mv [GeV]',
        'RES-Omega':'RES Omega','Wcut':'Wcut [GeV]','QEL-EM-XSecScale':'QE scale','MEC-EM-XSecScale':'MEC scale',
        'RFG-NucRemovalE@Pdg=1000060120':'C12 removal energy [GeV]'}
for i,ax in enumerate(axes.flat):
 if i>=len(names):ax.set_visible(False);continue
 series=np.array([r['theta'][i] for r in h])
 ax.plot([r['step'] for r in h],series,lw=1.5,color='#176b8c')
 ax.set(title=labels.get(names[i],names[i]),xlabel='Step');ax.grid(alpha=.15)
 ax.ticklabel_format(axis='y',style='plain',useOffset=False)
 if np.ptp(series)<1e-8*max(1.,abs(series[0])):
  span=max(1e-5,1e-3*abs(series[0]));ax.set_ylim(series[0]-span,series[0]+span)
  ax.text(.97,.95,f'Max change: {max(abs(series-series[0])):.1e}',transform=ax.transAxes,ha='right',va='top',fontsize=8)
 if names[i]=='Wcut':
  if s.get('cut_floor') is not None:ax.axhline(s['cut_floor'],color='#b63d3d',ls=':',label='Prepared-domain floor')
  if s.get('retired_Wcut_bound') is not None:ax.axhline(s['retired_Wcut_bound'],color='#b63d3d',ls=':',label='Previous fit bound')
  limit=s.get('fit_bounds',{}).get('Wcut',{}).get('lower')
  if limit is not None and ax.get_ylim()[0]<=limit<=ax.get_ylim()[1]:ax.axhline(limit,color='#9b7055',ls='--',label='Fit lower bound')
  if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7)
fig.suptitle(global_label+conditional_note,fontsize=11,bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#bbbbbb'))
fig.savefig(a.out/'parameter-history.png',dpi=180);fig.savefig(a.out/'parameter-history.pdf')
