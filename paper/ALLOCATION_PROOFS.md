# Counting reviews and sharing a list

These calculations expand Supplements N.2, N.3 and O.1–O.3. The two experiments use different cost assumptions. All statements are conditional on one fixed model and its eligible pool. A handwritten failure has value one. A correct answer has value zero. All denominators used for recall must be positive. Aggregate by taking the unweighted mean of the model-level ratios.

## A1. The price at which a printed screen beats a longer blank list

Consider $N\ge 1$ cases and an integer quota $1\le K\le N$. Share every boundary tie uniformly without replacement. For a fixed ranking and integer $t$, write $u_i(t)$ for the probability of reviewing case $i$ among the first $t$. A single random permutation within each tie couples all quotas as nested sets. Each $u_i(t)$ therefore increases weakly with $t$ and their sum is $t$. With failures $y_i\in\{0,1\}$, expected hits on the blank ranking are $H(t)=\sum_i u_i(t)y_i$.

Let a particular policy buy $m\in\{0,\ldots,N\}$ printed scores at unit cost, then $K$ handwritten reviews at price $c>0$ each. Let $A$ be its expected number of failures found. Eligibility is a shared cost and is omitted. Define

$$
D=\min\{d\in\{0,\ldots,N-K\}: H(K+d)\ge A\}.
$$

This set contains $N-K$ since $H(N)$ counts all failures. At the same allowance $m+cK$, the blank ranking gets $\min(N-K,\lfloor m/c\rfloor)$ extra slots. If $D=0$ it already does at least as well. Otherwise the printed policy wins strictly if and only if $\lfloor m/c\rfloor<D$, equivalently $c>m/D$. Capping at $N-K$ does not change the comparison since $D\le N-K$. When $D>0$ and $m>0$, at $c=m/D$ blank matches or exceeds $A$.

## A2. Giving every rule the same allowance

Change the allowance to $B=N+cK$. For $0\le m\le N$ the most reviews affordable after buying $m$ printed scores are

$$
J=\min\{N,\ K+\lfloor(N-m)/c\rfloor\}.
$$

This follows by solving $m+cJ\le B$ for integer $J$ and applying the pool cap. Use the $m$ lowest blank margins, in identifier order for ties, as candidates for prints. Review up to $J$ in order of increasing printed margin, then continue in blank order on the unprinted cases if there are slots left. Fractional tie weights denote expected use of integer slots. The bill for this rule is $m+cJ$. If $J<N$, the unspent balance is less than $c$. At $m=0$ and $c=1$ it can inspect the entire pool. The break-even comparison in A1 instead resets the allowance for each $m$.

## W1. One list, separate lists and writer disagreement

Now fix $R=32$ versions of each of $N$ photographs. Let $y_{ij}$ be a binary failure for photo $i$ and writer $j$. Put $f_i=\sum_j y_{ij}$, $F_j=\sum_i y_{ij}$ and $F=\sum_i f_i>0$. With one common list of quota $K$, write $u_i$ for its review probabilities. The expected hits across all writers equal $\sum_i u_i f_i$ by linearity. This is at most the sum of the $K$ largest $f_i$ because exchanging a lower count for a higher one can only increase that sum. With separate lists chosen in hindsight, each can target failures first, so the attainable ceiling is $\sum_j\min(K,F_j)$. Divide each numerator by $F$ for pooled recall. A writer with no failures adds zero to both sums and has no separate recall.

Two uniformly drawn distinct writers give different outcomes on photo $i$ with probability $2f_i(R-f_i)/(R(R-1))$. There are $R(R-1)$ ordered pairs. For either order of success and failure the count is $f_i(R-f_i)$. The reported disagreement is the mean over photographs. It does not isolate a cause of disagreement.

## W2. Using one writer as a reference

Choose writer $j$ as the reference and rank by that writer's increasing handwritten margin. Let $u_i^j(t)$ be the resulting inclusion probabilities at quota $t$. Evaluate this order only on the other $R-1$ people. Pooling over all choices of $j$, the fixed-quota comparison in O.1 gives

$$
\frac{\sum_j\sum_i u_i^j(K)(f_i-y_{ij})}{(R-1)F}.
$$

Each failure belongs to the target set for exactly $R-1$ reference choices. This comparison excludes the reference writer's own hits and assumes the ranking is available. O.3 changes both conditions.

## W3. Charging for one score at a time

Sample an ordered panel of $w\in\{1,2,4,8,16,32\}$ distinct writers uniformly. Each version costs one query. Assume all blank scores are available. For $s>0$ people with $M$ total reviews to divide, cap at $sN$ and write $\min(M,sN)=qs+e$ with $0\le e<s$. Given the panel and any reference writer, assign one extra slot to each of a uniform subset of $e$ of these $s$ people. Conditional on the panel, the reference and the assigned quotas, share every boundary tie uniformly. One common tie permutation drawn independently of the panel and quotas suffices. For any order with review vector $u$, each person's marginal weight is

$$
U_i(u;s,M)=
\begin{cases}
u_i(q),& e=0,\\
(1-e/s)u_i(q)+(e/s)u_i(q+1),&e>0.
\end{cases}
$$

Each person is in the subset with probability $e/s$. If $e>0$, $q<N$. Thus every quota in the formula is defined, including at the cap. Give all methods $B=N+wK$ calls after eligibility.

* Print spends $N$ on a ranking $p$ and $wK$ on reviews, so $a_i=u_i^p(K)$.
* Blank spends the full allowance on direct reviews up to the cap, so $a_i=U_i(u^b;w,B)$ with $b$ the blank ranking.

For these two rules a writer is included with probability $w/R$, giving expected hits $(w/R)\sum_i a_i f_i$. Print's pooled recall is independent of panel size.

First writer spends $N$ on one person's entire set and counts those failures. For $w>1$ let $a_i^j=U_i(u^j;w-1,wK)$. Each writer is first with probability $1/R$. Given that $j$ is first, another specified person is included with probability $(w-1)/(R-1)$. Expected hits are

$$
\frac{F}{R}+\frac{w-1}{R(R-1)}
\sum_j\sum_i a_i^j(f_i-y_{ij}).
$$

For $w=1$, omit the second term. There is no division among zero remaining writers. First writer and blank each find every failure in this case.

For each rule divide expected hits by $wF/R$, the expected total number of failures in the sampled panel. To see the interpretation, sum hits and failures separately over all equally likely ordered panels and then take the ratio. An unweighted average of panel recalls generally gives a different quantity and is undefined for a panel without failures. This accounting charges no acquisition time and establishes no optimality among adaptive policies.
