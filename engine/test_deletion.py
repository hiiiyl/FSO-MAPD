"""Standalone checks for deletion prices and the exact one-row/one-column update."""
from itertools import product
from pathlib import Path
import os
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

import confirm_run
import numpy as np
from frontier import deletion


def optimum(v):
    # Nonnegative complete matrices need no dummies for this direct calculation.
    return float(v[linear_sum_assignment(v,maximize=True)].sum())


def direct(v):
    base=optimum(v)
    return np.array([base-optimum(np.delete(v,j,axis=1)) for j in range(v.shape[1])])


def add_value(v,price):
    return max(0.,float(np.max(v-price,initial=0.)))


def check_with_row(v,u):
    n,m=v.shape
    price=deletion(v)
    aug=np.vstack((v,u))
    base=optimum(v)
    arrival=add_value(u,price)
    error=abs(arrival-optimum(aug)+base)
    # Current job j is gone and only the new carrier row has changed.
    joint=arrival-deletion(aug)
    for j in range(m):
        smaller=np.delete(v,j,axis=1)
        rest=np.delete(u,j)
        conditional=deletion(smaller)
        real=optimum(np.delete(aug,j,axis=1))-base
        expected=add_value(rest,conditional)-price[j]
        optimistic=add_value(rest,np.delete(price,j))-price[j]
        error=max(error,abs(real-expected),abs(real-joint[j]))
        assert real<=optimistic+1.e-8
        assert np.all(conditional>=np.delete(price,j)-1.e-8)
    assert error<1.e-8,error
    return error


def main():
    maximum=0.
    def check(v):
        nonlocal maximum
        before=v.copy()
        error=np.max(abs(deletion(v)-direct(v)),initial=0.)
        assert np.array_equal(v,before) and error<1.e-8
        maximum=max(maximum,error)
    count=joint=0
    for n,m in [(0,0),(0,3),(4,0),(1,1),(2,2),(3,2),(2,3)]:
        for values in product(range(3),repeat=n*m):
            v=np.array(values,float).reshape(n,m)
            check(v)
            count+=1
            u=np.arange(1,m+1,dtype=float)
            maximum=max(maximum,check_with_row(v,u))
            joint+=m
    print('enumerated matrices',count,'combined updates',joint)
    rng=np.random.default_rng(819)
    columns=0
    for case in range(5000):
        n,m=rng.integers(1,14,size=2)
        a=rng.integers(0,14,size=(n,m)).astype(float)
        if case%2==0:
            a*=rng.random((n,m))
        check(a)
        columns+=m
    print('random matrices',5000,'column tests',columns)
    joint=0
    for case in range(500):
        n,m=rng.integers(1,14,size=2)
        v=rng.integers(0,16,size=(n+1,m)).astype(float)
        if case%2==0:
            v*=rng.random((n+1,m))
        maximum=max(maximum,check_with_row(v[:-1],v[-1]))
        joint+=m
    print('random row updates',500,'combined updates',joint)
    # A counterexample to reusing today's column prices after committing.
    v=np.array([[5.,4.]])
    u=np.array([0.,3.])
    assert np.array_equal(deletion(v),np.array([1.,0.]))
    assert np.array_equal(add_value(u,deletion(v))-deletion(np.vstack((v,u))),[-1.,0.])
    assert add_value(u[1:],deletion(v)[1:])-deletion(v)[0]==2.
    print('counterexample: exact -1, optimistic 2')
    print('largest absolute discrepancy',maximum)


if __name__=='__main__':
    main()
