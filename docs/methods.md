# From single items to ranked lists

[Project overview](../README.md) · [Controlled experiments](experiments/controlled/README.md) · [Original benchmark](experiments/README.md)

## The recommendation problem

Each interaction is a contextual bandit round. The [simulator](../env.py) draws a user $x$, observes the policy's choices and returns a rating for each selected item. The next user is independent of the current choices.

The simulator and the policy have separate embeddings. The simulator generates a rating from a hidden user–item dot product plus Gaussian noise. The policy learns a score from the feedback it receives.

```math
f_\theta(x,a) = \phi_\theta(x)^\top \psi_\theta(a)
```

The two towers are embedding tables indexed by user and item IDs. Training uses sampled ratings. At evaluation time the simulator returns the conditional mean rating for each sampled pair, removing the extra rating noise while preserving randomness in users and actions.

## Single-item recommendation

[SoftmaxPolicy](../pg.py) converts scores into a distribution over the catalog $\mathcal{A}$. The normalizer $Z_\theta(x)$ sums over all items. The code computes its logarithm directly with a numerically stable log-sum-exp.

```math
Z_\theta(x) = \sum_{j\in \mathcal{A}} \exp(f_\theta(x,j))
```

```math
\log \pi_\theta(a\mid x) = f_\theta(x,a) - \log Z_\theta(x)
```

The two training objectives use the same scoring architecture. For a batch of $B$ sampled interactions, **REINFORCE** weights each log probability by its observed reward.

```math
L_{\mathrm{PG}} = -\frac{1}{B}\sum_{i=1}^{B} r_i \log \pi_\theta(a_i \mid x_i)
```

**Rating regression** fits the score to the observed rating.

```math
L_{\mathrm{reg}} = \frac{1}{B}\sum_{i=1}^{B} \left(f_\theta(x_i,a_i)-r_i\right)^2
```

Both policies collect feedback on their own recommendations and sample from softmax at evaluation. The losses have different units, so the [comparison](experiments/README.md#how-does-the-learning-rate-affect-single-item-recommendations) uses the expected rating of the selected item.

## Sampling a list without replacement

At position $t$, the available set $S_t$ contains the full catalog except for the first $t-1$ selected items. A Plackett–Luce policy assigns the following probability to an ordered list of distinct items.

```math
\Pi_\theta(a_{1:k} \mid x) = \prod_{t=1}^{k} \frac{\exp(f_\theta(x,a_t))}{\sum_{j\in S_t} \exp(f_\theta(x,j))}
```

[PlackettLucePolicy](../pl.py) implements two ways to draw from this distribution.

- **Sequential sampling** masks selected items with negative infinity, adds fresh independent Gumbel noise to the scores and takes the maximum at each position.
- **Gumbel-top-k** adds one independent standard Gumbel draw to each item score and takes the k largest perturbed scores in descending order. The ordering has the same distribution as sequential draws without replacement.

The samples agree in distribution for fixed scores. Either sampler can be paired with the exact PL loss. The [controlled experiment](experiments/controlled/README.md) compares both before switching the loss to SwR.

## Computing the exact loss in one batch

Once a list is drawn, the remaining set at each position consists of the selected suffix and all items outside the list. For example, in a catalog of A, B, C and D, a sampled list [B, D, A] leaves C outside the list. The denominators include [B, D, A, C], then [D, A, C], then [A, C].

In [exact_log_probs](../pl.py), a masked log-sum-exp combines all unselected items into one term. A reverse cumulative log-sum-exp over the selected scores and that final term supplies all denominators. This avoids rescoring the catalog at each position and avoids subtracting nearly equal probabilities. When the list covers the full catalog, the extra term is omitted.

## Where the approximation enters

For one list, let $R=\sum_{t=1}^k r_t$. The exact PL implementation computes the full conditional log probability. REINFORCE then uses the following loss, averaged over the batch.

```math
L_{\mathrm{PL}} = -R\sum_{t=1}^{k} \log \pi_\theta(a_t \mid x,a_{1:t-1})
```

Choosing an item early changes which items remain available. Weighting each conditional log probability by the total list reward accounts for the effect of an early choice on later rewards. The code detaches the rewards and differentiates through the log probabilities. “Exact” refers to the list log probability. The policy gradient is still a Monte Carlo estimate.

The **sampling-with-replacement (SwR) approximation** reuses the full-catalog normalizer $Z_\theta(x)$ at every position.

```math
L_{\mathrm{SwR}} = -R \left[\sum_{t=1}^{k} f_\theta(x,a_t) - k \log Z_\theta(x)\right]
```

For the [three-item example](../README.md#learning-from-a-list-of-recommendations), the PL probability of drawing A then B is $0.60\times0.75=0.45$. SwR uses $0.60\times0.30=0.18$ inside the logarithm. Both methods actually draw that ordered pair with probability 0.45.

The gap depends on the **probability mass removed**. Even a short list can remove most of the mass if a few items dominate the distribution. Reusing the full denominator generally produces a biased gradient.

## Two useful boundary cases

- **One item.** Both objectives use the same denominator at the first position, so their gradients agree for the same sampled action and reward.
- **The entire catalog.** Every item appears exactly once. With equally weighted positions, expected total reward is independent of the policy. The true reward gradient is zero, individual REINFORCE samples can still fluctuate, and the SwR approximation can give a nonzero gradient even in expectation.
