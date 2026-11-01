#!/usr/bin/env python3
"""Fresh native DFR adaptive observer with a support-onset outer map."""
from pathlib import Path
from direct_native_campaign import DirectCampaign
from validate_diffractive_rein_reduced import NATIVE_SOURCES
ROOT=Path(__file__).resolve().parents[1]
GENIE=Path('/Users/pbarham/opt/genie-dev')
def campaign(out):
    paths=[ROOT/'reference/diffractive_rein_crossings.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/diffractive-rein-crossings-build-command.json']+[GENIE/'src'/p for p in NATIVE_SOURCES]
    return DirectCampaign(out,ROOT/'out/reference/diffractive_rein_crossings',paths,genie=GENIE,timeout=180,native_profile='separate_ReinDFR_current_state_exactQ2_tPpi_support_crossings_onset_square;native_midpoint_density_and_phase_bounds;explicit_UpdateWQ2;positive_Epi_tcap;adaptive_error_status_NEval;not_default_DFRXSec')
