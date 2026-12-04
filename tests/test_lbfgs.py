import numpy as np
from genie_diff_scanner.inference.lbfgs import direction,update


def test_stiff_quadratic_descent_and_checkpoint_reconstruction():
    h=np.diag([1.,1000.]);x=np.array([3.,-3.]);g=h@x;memory=[];history=[(x.copy(),g.copy())]
    for _ in range(15):
        if np.linalg.norm(g)<1e-8:break
        d=direction(g,memory);alpha=1.
        while .5*(x+alpha*d)@h@(x+alpha*d)>.5*x@h@x+1e-4*alpha*(g@d):alpha*=.5
        new=x+alpha*d;ng=h@new;memory=update(memory,new-x,ng-g);x,g=new,ng;history.append((x.copy(),g.copy()))
    assert np.linalg.norm(x)<1e-8
    restored=[]
    for (x,g),(y,gy) in zip(history,history[1:]):restored=update(restored,y-x,gy-g)
    np.testing.assert_allclose(direction(np.ones(2),restored),direction(np.ones(2),memory),rtol=1e-14)
    assert update(memory,np.ones(2),-np.ones(2)) is memory
