#!/usr/bin/env python3
"""Derive exact sparse polynomial coefficients from pinned weak helicity source.

Development-only algebraic extraction, not numerical fitting. The restricted
AST evaluator accepts constants, local assignments and polynomial arithmetic.
It asserts linearity in FKR fields, lambda degree <=2 and Weinberg xi degree <=1.
Generated coefficients still require independent native Compute validation.
"""
import ast,hashlib,json,math,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
FIELDS=('Rminus','Rplus','Tminus','Tplus','S','B','C','R','T')
AMPLITUDES=('fMinus1','fPlus1','fMinus3','fPlus3','f0Minus','f0Plus')
NAMES=('P33_1232','S11_1535','D13_1520','S11_1650','D13_1700','D15_1675','S31_1620','D33_1700','P11_1440','P33_1600','P13_1720','F15_1680','P31_1910','P33_1920','F35_1905','F37_1950','P11_1710','F17_1970')
ZERO=(0,)*11

class Polynomial(dict):
    def __add__(a,b):
        b=as_poly(b);out=Polynomial(a)
        for k,v in b.items():out[k]=out.get(k,0.)+v
        return Polynomial((k,v) for k,v in out.items() if v!=0.)
    __radd__=__add__
    def __neg__(a):return Polynomial((k,-v) for k,v in a.items())
    def __sub__(a,b):return a+-as_poly(b)
    def __rsub__(a,b):return as_poly(b)+-a
    def __mul__(a,b):
        out=Polynomial()
        for x,c in a.items():
            for y,d in as_poly(b).items():
                k=tuple(i+j for i,j in zip(x,y));out[k]=out.get(k,0.)+c*d
        return Polynomial((k,v) for k,v in out.items() if v!=0.)
    __rmul__=__mul__
    def __truediv__(a,b):
        b=as_poly(b);assert set(b)=={ZERO};return a*(1/b[ZERO])
    def __rtruediv__(a,b):return as_poly(b)/a
    def __pow__(a,n):
        assert n in (0,1,2)
        return as_poly(1) if n==0 else a if n==1 else a*a

def as_poly(x):return x if isinstance(x,Polynomial) else Polynomial({ZERO:float(x)}) if x else Polynomial()
def variable(i):return Polynomial({tuple(int(j==i) for j in range(11)):1.})
def evaluate(node,env):
    if isinstance(node,ast.Constant):return node.value
    if isinstance(node,ast.Name):return env[node.id]
    if isinstance(node,ast.UnaryOp):
        x=evaluate(node.operand,env);return -x if isinstance(node.op,ast.USub) else x
    if isinstance(node,ast.BinOp):
        a,b=evaluate(node.left,env),evaluate(node.right,env)
        if isinstance(node.op,ast.Add):return a+b
        if isinstance(node.op,ast.Sub):return a-b
        if isinstance(node.op,ast.Mult):return a*b
        if isinstance(node.op,ast.Div):return a/b
        if isinstance(node.op,ast.Pow):return a**b
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='power':
        a,b=[evaluate(x,env) for x in node.args];return a**b
    raise ValueError('Unexpected expression AST: '+ast.dump(node))


def main():
    out=ROOT/'audit/full-port-execution-2026-10-31/weak-res/helicity-source';out.mkdir(parents=True,exist_ok=True)
    all_coefficients={};manifest={'source_pin':'b230cbdd6b35bedcd0725cd0962a9ff57d58d695','fields':FIELDS,'amplitudes':AMPLITUDES,'resonances':NAMES,'sources':{},'cases':[],'qualification':'source algebra only; independent native validation required'}
    for current in ('CC','NCp','NCn'):
        path=GENIE/f'src/Physics/Resonance/XSection/RSHelicityAmplModel{current}.cxx';source=path.read_text()
        manifest['sources'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        source=re.sub(r'/\*.*?\*/','',source,flags=re.S);source=re.sub(r'//[^\n]*','',source)
        constants={}
        for name in set(re.findall(r'\bk(?:Sqrt|\d+_Sqrt)[\d_]*\b',source)):
            if name.startswith('kSqrt'):
                parts=list(map(int,name[5:].split('_')));value=math.sqrt(parts[0]/parts[1] if len(parts)==2 else parts[0])
            else:
                a,b=name[1:].split('_Sqrt');value=int(a)/math.sqrt(int(b))
            constants[name]=value
        cases=dict(re.findall(r'case\s*\(k(\w+)\)\s*:\s*\{(.*?)break;',source,re.S));assert set(cases)==set(NAMES)
        records=[]
        for r,name in enumerate(NAMES):
            env={**constants,'xi':variable(1),'fkr_Lamda':variable(0),**{'fkr_'+field:variable(i+2) for i,field in enumerate(FIELDS)}}
            assignments=[]
            for lhs,expression in re.findall(r'(?:double\s+)?([\w.]+)\s*=\s*([^;]+);',cases[name]):
                expr=expression.strip().replace('fkr.','fkr_').replace('fAmpl.','fAmpl_').replace('TMath::Power','power')
                env[lhs.replace('.','_')]=as_poly(evaluate(ast.parse(expr,mode='eval').body,env));assignments.append({'lhs':lhs,'expression':expression.strip()})
            for a,amp in enumerate(AMPLITUDES):
                for exponents,value in sorted(env['fAmpl_'+amp].items()):
                    assert exponents[0]<=2 and exponents[1]<=1 and sum(exponents[2:])==1,(current,name,amp,exponents)
                    field=exponents[2:].index(1);records.append((r,a,field,exponents[0],exponents[1],value))
            manifest['cases'].append(dict(current=current,resonance=name,assignments=assignments))
        all_coefficients[current]=records
    header='''"""Exact weak RS helicity polynomial coefficients from GENIE b230cbdd.

Spin/isospin algebra: GENIE Collaboration, Costas Andreopoulos.
Generated by scripts/derive_res_weak_helicity.py; source/assignment correspondence
is saved under audit/.../weak-res/helicity-source. This is fixed polynomial
algebra, not a prediction interpolation. Lambda, FKR fields and sin²theta remain
live inputs. Output axes are (resonance, minus1/plus1/minus3/plus3/0minus/0plus).
"""
import jax.numpy as jnp
'''
    body=header+'\nFIELDS='+repr(FIELDS)+'\nNAMES='+repr(NAMES)+'\n\nCOEFFICIENTS = {\n'
    for current,records in all_coefficients.items():
        body+=f'    {current!r}: (\n'+''.join('        '+repr(row)+',\n' for row in records)+'    ),\n'
    body+='}\n\n'+'''def amplitudes(current, lam, fields, *, sin2theta=0.):
    """Evaluate all 18x6 amplitudes; fields must end in (18,9).

    Field order is FIELDS. Different resonances may have different FKR inputs;
    shared lambda and sin²theta broadcast over the leading point axes.
    """
    if current not in COEFFICIENTS:raise ValueError('Unknown weak helicity current')
    fields=jnp.asarray(fields)
    if fields.shape[-2:]!=(18,9):raise ValueError('FKR field axes must be (18,9)')
    records=COEFFICIENTS[current]
    r,a,f,l,x,c=zip(*records)
    r,a,f,l,x=jnp.array(r),jnp.array(a),jnp.array(f),jnp.array(l),jnp.array(x)
    terms=fields[...,r,f]*jnp.asarray(lam)[...,None]**l*jnp.asarray(sin2theta)[...,None]**x*jnp.array(c)
    result=jnp.zeros(terms.shape[:-1]+(108,),dtype=terms.dtype).at[...,r*6+a].add(terms)
    return result.reshape(result.shape[:-1]+(18,6))
'''
    module=ROOT/'src/genie_diff_scanner/models/res_weak_helicity.py';module.write_text(body)
    manifest['coefficient_counts']={k:len(v) for k,v in all_coefficients.items()};manifest['generated_module_sha256']=hashlib.sha256(module.read_bytes()).hexdigest()
    (out/'correspondence.json').write_text(json.dumps(manifest,indent=2)+'\n');print(manifest['coefficient_counts'])

if __name__=='__main__':main()
