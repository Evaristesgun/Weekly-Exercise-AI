"""Run with python3 demo.py. Original teaching examples, no data downloads."""
from collections import Counter
from math import comb, fsum, log, sqrt
import re

# The order below is Q1, Q2, A, B. Both queries have the very same claim.
CLAIM = "Positive x and y sum to two. Their product is at most one."
STATEMENTS = [CLAIM, CLAIM, "The sum of two squares bounds twice the product.",
              "Three positive numbers have geometric mean at most their arithmetic mean."]
PROOFS = [
    "Write the gap as a square. Since x plus y is two, one minus xy is the nonnegative square of half their difference.",
    "Apply concavity of the logarithm to the mean of x and y. The average of the logarithms is at most zero. Exponentiate.",
    "Write the gap as the nonnegative square of the difference of u and v. Expanding gives u squared plus v squared minus twice uv.",
    "Apply concavity of the logarithm to the mean of three numbers. Exponentiate the average of their logarithms to recover the geometric mean."
]

def tfidf(texts):
    bags = [Counter(re.findall("[a-z]{2,}", s.lower())) for s in texts]
    df = Counter(w for bag in bags for w in bag)
    result = []
    for bag in bags:
        vec = {t:f*(1+log((1+len(texts))/(1+df[t]))) for t,f in bag.items()}
        length = sqrt(fsum(v*v for v in vec.values()))
        if length == 0:
            raise ValueError("Empty text after tokenization")
        result.append({t:v/length for t,v in vec.items()})
    return result

def cosine(u, v):
    return fsum(n*v.get(t,0.) for t,n in u.items())

def margins(matrix, tol=1e-12):
    (a,b),(c,d) = matrix
    return (a-b,d-c), min(a-b,d-c)>tol

def switch(texts):
    q1,q2,a,b = tfidf(texts)
    matrix = [[cosine(q,v) for v in (a,b)] for q in (q1,q2)]
    return matrix, margins(matrix)

def alignment(matrix, threshold=0.5):
    """Small exact demo. Each step may be skipped. A candidate step is used at most once."""
    if not matrix or not matrix[0] or any(len(row)!=len(matrix[0]) for row in matrix):
        raise ValueError("Need a nonempty rectangle")
    states = {0:(0.,())}
    for i,row in enumerate(matrix):
        nxt = states.copy()
        for mask,(val,pairs) in states.items():
            for j,sim in enumerate(row):
                bit = 1 << j
                if mask & bit or sim <= threshold:
                    continue
                score = val + (sim-threshold)
                if score > nxt.get(mask|bit,(0.,()))[0]:
                    nxt[mask|bit] = score, pairs+((i,j),)
        states = nxt
    return max(states.values(),key=lambda x:x[0])

def exact_mcnemar(b,c):
    if any(type(v) is not int or v<0 for v in (b,c)):
        raise ValueError("Need discordant counts for independent paired binary units")
    return min(1., 2*sum(comb(b+c,k) for k in range(min(b,c)+1))/2**(b+c))

if __name__ == "__main__":
    for name,view in (("Statement",STATEMENTS),("Proof",PROOFS)):
        matrix,(delta,ok) = switch(view)
        print(name, "   A       B")
        for k,(a,b) in enumerate(matrix,1):
            print(f"  Q{k}     {a:.4f}  {b:.4f}")
        print("Signed margins",*(f"{d:+.4f}" for d in delta),"  Both pass?",ok)
    assert not switch(STATEMENTS)[1][1] and switch(PROOFS)[1][1]
    assert not margins([[1,0],[.4,.3]])[1]   # A positive sum can hide a failed direction.
    assert not margins([[1,0],[.3,.3]])[1]   # Nor does a tie count.
    print("\nSynthetic step similarities. Rows are query steps, columns are candidate steps.")
    for matrix in ([[.95,.12],[.90,.18]], [[.83,.15],[.25,.84]]):
        value,pairs=alignment(matrix)
        print(matrix, f"max={max(map(max,matrix)):.2f}  matched surplus={value:.2f}", pairs)
    assert alignment([[.1,.2],[.2,.1]])==(0.,())
    assert len(alignment([[.9,.8],[.85,.1]])[1])==2
    print("\nSeparate hypothetical sample of 100 independent families.")
    print("Both 40, trained only 20, frozen only 10, neither 30.")
    print(f"Difference {(20-10)/100:+.0%}, two-sided exact p = {exact_mcnemar(20,10):.6f}")
    assert exact_mcnemar(0,0)==1 and exact_mcnemar(6,0)==.03125
