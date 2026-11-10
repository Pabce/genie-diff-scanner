#!/usr/bin/env python3
"""Build the local, system-math-only literal PhotonCOH Born arithmetic asset.

The standalone object extracts just the two scalar expression trees from the
pinned user-supplied GENIE source. It links no GENIE or ROOT libraries.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


BORN_SHA256='0de83f7fb737deb3d03d75e0d6a95843ffb3041c93c4306c5787721705b0f727'
HEADER='''#include <cmath>
namespace TMath {
  inline double Power(double x,int y) { return std::pow(x,static_cast<double>(y)); }
  inline double Max(double x,double y) { return x>=y ? x : y; }
}
constexpr double kPi=3.141592653589793238462643383279502884;
constexpr double kPi2=kPi*kPi;
'''


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def expression(source,letter,name):
    signature=f'double Born::PXSecPhoton_{letter}(double s12, double s13, double Q2, double ml2)'
    tail=source.split(signature,1)[1]
    begin=tail.index('{')
    end=tail.index('\n}',begin)
    body=tail[begin:end+2]
    body=body.replace('falpha.Rho2()','alpha2').replace('fsw2.Re()','sw2')
    return ('extern "C" double '+name+'(double s12,double s13,double Q2,double ml2,'
            'double kMw2,double alpha2,double sw2)\n'+body+'\n')


def build(source, directory, compiler):
    if digest(source)!=BORN_SHA256:
        raise ValueError('Expected exact pinned Born.cxx source')
    directory.mkdir(parents=True,exist_ok=True)
    native=source.read_text()
    code=directory/'photon_coherent_literal.cc'
    library=directory/'libdiff_xsec_photon_literal.dylib'
    receipt=directory/'build.json'
    if any(p.exists() for p in (code,library,receipt)):
        raise FileExistsError('Fresh arithmetic asset directory required')
    with code.open('x') as out:
        out.write(HEADER+expression(native,'T','diff_xsec_photon_transverse')+
                  expression(native,'L','diff_xsec_photon_longitudinal'))
    command=[compiler,'-std=c++17','-O2','-ffp-contract=on','-dynamiclib',
             '-Wl,-install_name,@rpath/libdiff_xsec_photon_literal.dylib',str(code),'-o',str(library)]
    subprocess.run(command,check=True)
    link=subprocess.check_output(['/usr/bin/otool','-L',str(library)],text=True)
    if any('/usr/lib/' not in s and '@rpath/libdiff_xsec_photon_literal.dylib' not in s
           for s in link.splitlines()[1:]):
        raise ValueError('Unexpected linked dependency in arithmetic-only asset')
    record=dict(command=command,compiler_version=subprocess.check_output([compiler,'--version'],text=True),
                pinned_source=str(source),pinned_source_sha256=BORN_SHA256,generated_source_sha256=digest(code),
                asset=str(library),asset_sha256=digest(library),linked=link)
    with receipt.open('x') as f:
        json.dump(record,f,indent=2)
        f.write('\n')
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--born-source',type=Path,required=True)
    parser.add_argument('--output-directory',type=Path,required=True)
    parser.add_argument('--compiler',default='/usr/bin/clang++')
    args=parser.parse_args()
    print(build(args.born_source,args.output_directory,args.compiler))
